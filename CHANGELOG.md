# Changelog

All notable changes to plank are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Native Rust vision support for LeanQwen (`qwen3vl_merger`) and NemoChonk (`pixtral`).**
  Both models now load their `mmproj` vision projector (`engines.json` `"vision"` role),
  encode PNG/JPEG images in pure safe Rust, and inject visual embeddings into CPU and
  Metal prefill (with 3D M-RoPE on Qwen4 and `[IMG_BREAK]`/`[IMG_END]` on NemoChonk).
  `TOOLS_PROMPT_QWEN` now advertises `view_image`.

- **Parallel memory extraction alongside interactive main turns.** Queued memory
  extraction jobs now run alongside incoming turns via `generate_multiplexed` when
  supported, suppressing redundant idle-interruption notices.

- **Localhost access in `visit_page`.** Enables `OBSCURA_ALLOW_PRIVATE_NETWORK=1` at
  startup unless overridden in the environment so coding agents can inspect local dev
  servers.

- **NemoChonk (Mistral 5) on Metal and CPU.** Native Rust engine for
  `NemoChonk-Nano-95B-A7B-Preview` with multi-step MTP speculation, directional
  steering, Mistral `[TOOL_CALLS]name[ARGS]{json}` tool parsing, and forked-slot
  parallel sub-agent fan-out.

- **Parallel `/btw` multiplexing on native engines.** Native engines now
  implement `supports_aside`, `supports_forked_aside`, and
  `supports_multiplexing` (`generate_multiplexed`), so `/btw` answers alongside
  the live main turn instead of waiting for a turn boundary.

- **Batched idle suggestion and memory extraction.** When both a prompt
  suggestion and a queued memory pass are ready on a batch-capable engine, they
  decode together over the shared live prefix (`generate_batch_capped` with
  per-slot `BatchSlotOpts`).

- **`--barebone` includes `edit` and `bash`.**

- **The memory pass can be watched and stopped.**
  Clicking a footer `✍️`
  opens a closable panel showing the extraction pass's conversation: its
  task, its reasoning, the verdict reply as it streams, and how it ended. The
  panel stays up across passes and turns until closed (Esc, `[■]`, a second
  click), and keeps the last pass after it ends. **Ctrl+B** toggles the same
  panel; pressed while a pass runs, it stops the pass and opens the panel, and
  the queued notes wait for the next turn instead of restarting at the next
  idle moment. TUI only: the plain REPL keeps Ctrl-B as cursor-left.

- **Qwen4 runs parallel sub-agents as one batch.** A block of `agent` calls
  decodes as forked slots in batched passes instead of one sub-agent after
  another, so four sub-agents read the weights once per step. A sub-agent
  that finishes runs its tools while the others keep decoding, the last slot
  decoding alone speculates with MTP, memory is bounded with a fall-back to
  serial, and a sub-agent's GPU request can unload the model mid fan-out.

### Changed

- **`tdk` debug mirror port moved from `7878` to `8086`.**

### Fixed

- **Mistral tool calls and single-line `<think>` blocks (`trace-stream` 0.2.0).**
  `[TOOL_CALLS]` mentioned in reasoning prose inside `<think>` no longer trips
  the Mistral parser, and `ThinkCodeSpan` caps open backtick spans at 64 bytes
  so empty ` `` ` in a single-line `<think>` cannot swallow `</think>` and drop
  subsequent tool calls.

- **A force quit saves the session and prints the stats table.** The second
  Ctrl-C that force-quits a stuck turn used to exit with nothing saved and no
  token table. It now saves the session as of the last finished step (the
  transcript; a resume prefills it again) and prints the usual table. During
  the background memory pass that second Ctrl-C quits normally, as Ctrl-D
  does, and an interrupted memory pass now leaves a line in the scrollback.

## [8.0.0] - 2026-12-07

plank 8.0 is the first release with no C engine and no DeepSeek. Qwen4-35B-A3B
becomes the default model on a native Rust engine with MTP speculation and
directional steering; Gemma, Flint and Inkling round out the catalog. This
section covers everything since 7.0.0, including the 7.1 line.

### Added

- **Qwen4-35B-A3B is the default model, on plank's own Rust engine.** The
  new `qwen4fast` engine (Q4_K experts, 63 GB) and `qwen4` (Q8_0 experts,
  80 GB) run Qwen4 natively on Metal or on CPU threads
  (`PLANK_QWEN4_CPU=1` forces the CPU), with no C anywhere in the build.
  The hashed n-gram embedding table stays memory-mapped on disk, so resident
  memory is far below the file size, and the KV costs about 26 KB per token.
  First launch offers `qwen4fast` in the engine menu, which still dims what
  the machine cannot run; Gemma, Flint and Inkling remain one `/engines`
  away.
- **Qwen4 speculates with its own MTP head.** The draft layer ships inside
  the main GGUF, so no companion file is needed. Measured on an M5 Max
  (Q4_K): 82.9 tok/s plain against 114.8 tok/s with MTP, a 1.39x speedup at
  86% draft acceptance, with greedy output token-for-token identical.
- **Directional steering is back, on Qwen4.** `--dir-steering NAME`, `/steer`,
  profile `steering` blocks and the footer badge work on any engine whose
  `supports_steering()` is true, which today is Qwen4 on both the CPU and
  Metal. The steering variant is part of the KV snapshot's identity, so a
  checkpoint taken under one direction is never restored under another.

- **ESC ESC and `/rewind`: go back to before an earlier prompt.** Two Escapes
  within 800 ms on an empty prompt open a picker of the recent prompts, then
  ask what to restore: the conversation and the files, the conversation only,
  or the files only. The prompt comes back in the editor to change and send
  again. `/rewind [n [both | chat | files]]` does the same by number, and
  numbers match `/fork` and `/tree`. The conversation half is a fork, so the
  old branch stays in `/tree` and the cached prefix is reused; the file half is
  `/undo`'s snapshot for that turn. Session-start context (the date line, git
  status) takes a number but is never offered. Mid-turn a single Escape still
  interrupts, as before.

- **`/undo`: put back the files the agent changed.** Each turn snapshots the
  files its tools are about to write: a full copy per changed version under
  `~/.plank/file-history/<session>`, one snapshot per turn, no git needed. `/undo` restores the files to before the
  last turn, `/undo 2` before the one earlier, `/undo list` shows the snapshots,
  and `/undo redo` reverses a restore. A file the agent created is deleted, a
  deleted one comes back, and permissions survive. `/checkpoint` now records the
  files too, and `/rollback <name> --files` (or `--files-only`) returns to them.
  `edit`, `write` and the CSV editor are tracked where they resolve a write
  path; `bash` is tracked by the files and redirect targets a command names, so
  `rm -rf src`, `sed -i f` and `echo x > f` are covered but a command that
  writes files it never names is not. Off with `tools.fileHistory: false`.

- **Git guard for the `bash` tool (`tools.gitGuard`).** A command that throws
  work away or rewrites history (`git reset --hard`, `git clean -f`, a force
  push, `branch -D`, `checkout -- .`, `restore`, `rebase`, `stash drop`, and a
  few more) now asks first, or is refused when nobody can be asked (`--ui
  console`). The scan is quote-aware, so `echo "git reset --hard"` is data, and
  it sees chains, subshells, `$(...)`, `sh -c`, `eval`, `sudo`/`env` prefixes
  and `git -C dir`. Values: `ask` (default), `block`, `off`. It catches
  accidents; the sandbox is still the boundary.

- **Launch shows every KV cache tier at once.** The launch screen now lists
  all tiers up front, a checkmark for a cached one and a bar for a pending
  one, instead of restarting a single bar per tier. It appears with the
  first prefill, so engines that never prefill stay silent. The plain REPL
  prints the plan once, before the first stage note, when a cacheable tier
  will rebuild.

- **PowerShell as a shell dialect** (#89, step 3). `tools.shell: "powershell"`
  runs the `bash` tool's commands and the `!`/`!!` escapes in PowerShell
  (`pwsh` when it is on `PATH`, else Windows PowerShell 5.1) with UTF-8 output,
  and adds a short note to the system prompt saying so, which changes the
  prompt fingerprint and so takes effect in a new session. The default stays
  `"posix"`, so the prompt and the C parity fixtures are unchanged. Hooks
  always run POSIX `sh`.

- **Linux and Windows builds** (#89, phases 1 and 2). plank builds, lints and
  tests on Linux and Windows with the echo stub, Gemma and Flint on the CPU. Desktop integrations (clipboard
  text and images, open, sound, notifications, memory pressure) go through
  `platform::desktop` with a tool list per OS. On Windows the bash tool and
  hooks run a POSIX shell found on `PATH` or under Git for Windows
  (`PLANK_SHELL` overrides it, and a missing one is named as such), every
  spawned tree lives in a Job Object so a stop or timeout ends all of it, and
  worktree build directories are linked with a junction when a directory
  symlink needs privileges the account lacks.

- **Windows `bash` sandbox** (#89, step 4). Model `bash` commands run at
  Low integrity: plank starts the shell suspended, swaps in a Low copy of its
  own token, and resumes it, so it can read as before but write only where a
  Low label allows. At the first confined command the write roots (the
  workspace, toolchain caches, `writablePaths`) get a Low label, recorded in
  `~/.plank/sandbox/low-labels` and removed when plank exits, or at the next
  launch after a crash, unless another live plank still uses the root.
  Confined commands get their own `%TEMP%\plank-low`. A command that cannot
  be lowered fails to start. While a root is labelled, other Low-integrity
  processes can write there too; a one-command grant of a protected root
  lasts until plank exits.

- **Linux write sandbox, and containment on every OS** (#89, step 4). On
  Linux 5.13+ model `bash` commands run under a Landlock ruleset holding
  writes to the same roots as on macOS (the working directory, temp dirs,
  toolchain caches and `writablePaths`; reads stay open), built with the raw
  syscalls and applied in the child before `exec`, so a command that cannot
  be confined fails to start rather than running loose. The sandbox is now on
  by default everywhere, which also turns on the `write`/`edit` workspace
  check on Linux and Windows. Where `bash` cannot be confined (Windows, or a
  kernel without Landlock) both front ends say so at startup.

- **`--cpu` / `--cuda` / `--metal` pick the native engines' device, and Gemma
  runs on CUDA** (#89, step 5). Gemma and Flint used to take Metal when there
  was one and the CPU otherwise, whatever the flag said. An explicit backend
  is now used or the engine fails to open with a reason, and with none they
  try Metal, then CUDA, then the CPU. A new `cuda` cargo feature builds Gemma
  on candle's CUDA backend (it needs the CUDA toolkit); Flint has no CUDA
  kernels and stays on the CPU off macOS. The startup line names the device.
  CI now runs the native engine crates' tests on Linux and Windows.

- **Flint, a native engine.** `plank --model flint` downloads and runs
  Recursive's Flint (40B mixture-of-experts, NVFP4, ~22.9 GB) on plank's own
  Rust engine, `crates/flint-engine`, with NVFP4 kernels for Metal and the
  CPU over gemma-engine's session, KV cache and sampler. No C and no
  `refs/ds4` needed. Its transcripts are a family of their own (`.flint.kv`),
  its tool calls use Flint's `<tool_call>`/`<arg_key>`/`<arg_value>` dialect,
  and its KV truncates exactly, as Gemma's does. On Metal a token decodes
  through one command encoder (`decode.rs`) over an f16 KV cache, and prefill
  runs grouped experts and fused FlashAttention-style kernels in f16. On an
  M5 Max it decodes at about 165 tok/s on a short context, ahead of Ollama up
  to about 9K tokens and 7% behind at 18K; prefill is 1.7 to 3.2 times slower
  than Ollama. See `docs/FLINT.md`.

- **Ignored tool arguments are named.** A tool call carrying an argument the
  tool does not take now gets a note in its result naming it and the
  arguments the tool does take (for `bash`, also the folder commands run in),
  instead of the argument being dropped silently.

- **Prefill and KV events in `/repro` dumps.** Every dump has a `## KV events`
  section listing, oldest first, the warm-up prefill before the first turn,
  each generation's prefill size and reuse (with a `full rebuild` note when
  nothing was reused), ladder restores and micro-compaction decisions. Its
  header carries the build's commit, with `-dirty` when the tree had changes.
  Rare anomalies (an assistant reply committed with no text, a held reply
  released as one message) also go to `~/.plank/repro/kv-anomalies.log`, so
  they still appear after a resume in another process. Under `PLANK_KV_DEBUG`
  the same lines are written to that file as they happen.

- **A force quit records where the turn was stuck.** A second Ctrl-C that
  forces the quit writes the status line on screen, how long the interrupt had
  gone unacknowledged, and the last KV event to the debug log.

- **`/buddy on|off|install`.** An animated buddy stands on the rule above
  the prompt while plank is idle, in kitty, Ghostty and Warp (outside tmux).
  Buddies are the folders of the public `aovestdipaperino/plank-buddies`
  repository, the first being `minions`; a user has one, and installing
  another replaces it. `on` with none installed, and `install`, offer them as
  a menu. Its clips play one after another, one named with a final letter
  three times in four and otherwise the next one named with a final digit,
  decoded once by `ffmpeg` at half resolution with the white background
  keyed out. kitty and Ghostty draw it with Unicode placeholders, so it is
  ordinary cells in the frame; Warp draws images only at the cursor, so
  there it is placed after each frame and removed whenever an overlay lands
  on its place. On and off are remembered across launches by
  `~/.plank/buddy.on`, and the TUI puts a buddy left on back at startup.

- **`/hints on|off`: brief programming hints.** With hints on, the model now
  and then adds a one- or two-sentence `> **Hint:**` aside on the concept
  behind what it just did, grounded in code it examined. The instruction
  joins the conversation once, later changes are one-line notes at a turn
  boundary, so nothing cached is rewritten; compaction re-sends it, and new
  and resumed sessions start off (upstream ds4 `6546ae5`).

- **Conversation prefixes (`--prefix-file`, profile `prefix`).** A file of
  scripted `USER:` / `ASSISTANT:` turns is placed between the system prompt
  and the conversation, so the model continues in the manner they
  demonstrate. Read once at launch, never saved or compacted, in the format of
  ds4's `--prefix-file` (upstream `b0a147a`).

- **`context.resumeAcrossCompaction` (experimental, off by default).** A reply
  the context window cuts off is continued in the same assistant message
  after compaction instead of ending cut short (upstream ds4 `e33a5b2`): the
  summary reads the start of the reply, its end is re-opened (with no
  reasoning step when it stopped in the answer, inside `<think>` when it
  stopped there), and the model carries on mid-sentence. Checked on Gemma 4
  E4B. At most four times a turn; when compaction cannot
  make room, what was written is kept as before. The reasoning budget spans
  the whole reply, so a reply cut inside its reasoning cannot buy a fresh
  budget with each compaction.

- `crates/plank-lib`, the vectors.json and profile file handling shared with
  `pt`: plank's `steervec` now reads the store through it, and `pt install
  <repo>:<path>` uses it to merge vectors files and install profiles.
- **Provider endpoints are checked at startup.** `--provider` asks the
  endpoint's `/models` for the model before the first turn: a refused key
  (401/403) or a model the server does not list fails startup with the
  server's message, the key variable, and the models it does offer (closest
  names first, at most 20). An unreachable server warns and continues; a
  llama.cpp server's lone model matches any name. Sub-agent definitions on a
  provider get the same check, once per provider, URL and model.
- **The context window and output cap come from OpenAI-compatible servers
  too.** With no `-c`, the window is read from wherever the server reports
  it — vLLM `max_model_len`, llama.cpp `meta.n_ctx` (or `/props`),
  OpenRouter `top_provider.context_length`, LM Studio's and Ollama's loaded
  context — as it already was from Anthropic's `max_input_tokens`. A reported
  output cap (OpenRouter `max_completion_tokens`, Anthropic `max_tokens`)
  clamps every request. On an OpenAI-compatible server with a known window, a
  cap that cannot fit beside the prompt is left out instead of sent, so the
  default `-n` no longer gets every request rejected by a 32K vLLM model.
  `src/remote/limits.rs`.

- **`/steer` switches direction without a restart.** The new vector is
  swapped into the running Qwen4 model and applies to the tokens generated
  next; the conversation so far keeps what the old direction produced, so the
  KV ladder's rungs are dropped, as for a scale change. An engine that refuses
  the switch falls back to restarting into the direction with the session
  resumed. A GPU-yield reload
  re-applies the switched direction before the KV is restored.

### Fixed

- **The Windows build compiles again.** v7.1.1 shipped without a Windows
  binary: a note the app shows when an engine plugin restarts needed a call the
  Windows build lacked. Nothing else changed.

- **CI cached PDFium at the wrong place on macOS and Windows** (#89, step 6).
  The download lands in `~/Library/Caches/pdfium-rs` and
  `%LOCALAPPDATA%\pdfium-rs` there, not `~/.cache/pdfium-rs`, so those jobs
  re-downloaded it on every run. Each job now caches all three locations and
  checks the one its OS uses.
- **WASM guest hashes no longer depend on the builder's home directory**
  (#89, step 6): the guest build scripts remap the Cargo home and source paths.
  Hashes reproduce between Linux and macOS builders; a Windows build still
  differs (FINDINGS.md). The scripts also work where only `sha256sum` exists,
  and with Git Bash's `*`-marked output.
- **The logo in the classic Windows console** (#89, step 6) uses half blocks:
  conhost's usual font lacks the quadrant glyphs `logo-art` picks for an
  unknown terminal. Windows Terminal keeps quadrants.

- **`read` on a PDF outside the build machine** (#89, step 6). liteparse
  loads PDFium at runtime and looks only in the builder's download cache and
  beside `current_exe`, so a released binary could not find it. plank now
  points `PDFIUM_LIB_PATH` at a PDFium shipped beside the real binary or in
  `../lib` (a Homebrew keg), unless the variable is already set. The release
  archives must ship the library for this to find it.
- **`--debug` reaches the console on Windows** (#89, step 6). The stand-in for
  the Unix-only `turbo-debug-client` now speaks its protocol: a shared,
  non-blocking lock probe of `tdk.lock` and the TCP handshake.

- **`glob` on Windows** (#89, step 3) accepts `\` as a separator, matches
  names case-insensitively as the filesystem does, and checks containment
  with the case- and prefix-insensitive comparison the write tools use.

- **Writes into new directories pass the workspace check on every OS.** A
  file tool writing several directories below the workspace that did not
  exist yet was judged by a lexical path, which on Windows lacked the `\\?\`
  prefix the canonical roots carry (on macOS, in a workspace under `/tmp`,
  the `/private` one), and so
  was refused. The deepest existing ancestor is now canonicalized for both the
  target and the roots, and on Windows the comparison ignores case.

- **Flint edits that repeat `path` are accepted.** Flint often gives `path`
  again at the end of an `edit` call; a key repeated with the same value is
  now dropped instead of rejecting the call. Two different values are still
  refused, with a message asking for each argument once.

- **No more Qwen parse errors on Flint's tool calls in `/btw` and the tdk
  console.** The `/btw` aside rendered Flint's tool calls as Qwen's; it now
  uses the model's own dialect, and trace-stream 0.1.9 recognises Flint's
  calls for renderers that are not told the dialect. Tests no longer write to
  the real `~/.plank/tool-call-errors.log`.

- **A turn stuck re-issuing a refused tool call now ends on its own.** The
  loop guard blocked a call repeated with identical arguments, but ended the
  turn only after three refused stanzas in a row, which a single real call
  between relapses reset to nothing. A model that answered each block with one
  genuine call and then re-issued the same refused call could loop for an hour
  (a 70-minute repro of exactly this is what found it). The turn now also ends
  once a call has been refused across four stanzas, consecutive or not,
  clearing only when the model strings two clean stanzas together.
- **The `/hints` instruction is never mistaken for your prompt** in session
  listings, the window title or the turn-finished notification.

- **A conversation at the window's edge can still be compacted.** A reply
  used to run to the window's last token, after which the summary request no
  longer fit and compaction could not run. Turn passes now stop short of the
  window by what a summary needs, the summary pass reads the longest prefix of
  the conversation that leaves it room (a session already over the edge is
  summarized in part, the rest kept word for word), the summary is capped at
  an eighth of the window up to 4096 tokens, and a rebuild that would leave no
  room to work is refused with the conversation untouched. Ported from
  upstream ds4 `e33a5b2`.
- **A tool call the window cuts off is dropped, not reported as malformed.**
  When a pass runs into the window part way through a tool call, nothing of
  it runs and its partial arguments no longer stay in the conversation behind
  an "incomplete DSML tool call" error. plank compacts and tells the model the
  call did not run, so it can retry in smaller pieces, at most twice a turn
  (upstream ds4 `e33a5b2`).
- **A prompt too big for the window is refused instead of sticking.** A
  pasted message that could not fit beside the system prompt stayed in the
  conversation, where compaction had to keep it word for word, so every later
  turn failed too. It is now taken back with "user message is too large for
  --ctx N" and the session carries on (upstream ds4 `e33a5b2`).

- **A tool result whose image the model refused stays in context.** When the
  engine rejected an image observation (an invalid embedding, a model without
  vision), plank tokenized nothing for it, so the whole tool result vanished
  from the model's view while the transcript still showed it. It now falls
  back to the observation's text, as upstream ds4 does since `e1711c2`.

- **A provider prompt bigger than estimated no longer fails the turn.** plank
  sized a provider's prompt at four bytes a token, with the tool schemas left
  out, so a session on a 32K vLLM model sent a 16,000-token cap beside a
  16,769-token prompt and the server refused it (`maximum context length is
  32768 tokens`). The provider engine now scales its estimate by what the
  last pass was actually billed, so compaction starts when the real window is
  nearly full; a request the server still rejects for prompt plus cap is
  retried once without the cap; and a prompt that overruns the window on its
  own makes both front ends compact and retry the pass, once per turn.
- **A spinner verb with a space or an emoji shimmers whole.** The sweep
  started at the verb's last space, so "Weighing souls…" left "Weighing"
  plain, and it stepped by character, splitting emoji across colours.
- **A profile session no longer re-prefills its whole prompt on the first
  turn.** The startup warm-up tokenized the system prompt as composed, but a
  turn rebuilds it from the transcript with trailing whitespace trimmed. A
  profile's prompt ends in a newline, so the first prompt diverged one token
  short of the restored KV and rebuilt it from zero (19,329 tokens on a
  d3v1l launch). The warm-up now keys and tokenizes the trimmed text. Each
  profile builds its prompt cache once more on the next launch.

### Changed

- **Platform docs** (#89, step 9). `docs/PLATFORMS.md` has the support matrix
  (engines, backends, sandbox and desktop features on each OS), the build
  requirements per OS including the CUDA and ROCm builds, the memory floor,
  and what is not done yet.
  The README and the crate's description no longer say macOS only.

- **Notifications on Linux and Windows borrow the host terminal's identity**
  (#89, step 7), as they already did on macOS. `notify-send` gets a
  `desktop-entry` hint for kitty, GNOME Terminal, Konsole, Alacritty, Tilix,
  WezTerm, Ghostty or VS Code. Inside Windows Terminal the toast is shown
  under its installed package's app id, falling back to Windows PowerShell's.

- **A native engine opens the model's own context by default.** With no
  `-c`, Gemma and Flint open the file's whole trained window when its KV fits
  in half of RAM, and otherwise the window whose KV fits a third of RAM.

- **Flint gets tool hints in its own terms.** A running job's hint names the
  `bash_status` and `bash_stop` tools (Flint ran `bash_status` as a shell
  command), and its system prompt asks it to put code straight into a write
  or edit call rather than drafting it while thinking.

- **The memory pass asks for a quick answer.** The background extraction
  prompt tells the model not to overthink a short background task.

- **Sub-agents fan out up to 32 wide by default.** `agents.maxParallel` now
  defaults to 32 (it was 4) and clamps at 32 (it was 16), and a provider
  engine serves up to 32 concurrent sidechains (it was 8). Local engines still
  run sub-agents one at a time. Against an online provider a wide fan-out can
  hit rate limits sooner; lower `agents.maxParallel` if it does.

- **Micro-compaction gives back a share of the transcript that depends on
  where its edit sits.** An opportunistic pass must reclaim 20% of the
  transcript's tokens when its first edit is in the newest tenth, nothing from
  a tenth to three tenths back, 5% from three tenths to half way, and 10% at
  half way or older. A pass that falls short is refused before the engine is
  touched, and the refusal is logged under `PLANK_KV_DEBUG`. The forced pass
  that runs at the compaction trigger is not gated.
- **The micro-compaction notice says how much it reclaimed.** It now reads
  `microcompacted: cleared N old tool result(s), reclaimed X KB`, in the
  thinking grey.

- **Steering directions are named.** `--dir-steering NAME` loads a direction
  stored for the model in `~/.plank/models/vectors.json`, the file `pt
  vectorize … -n NAME` writes, keyed by the model's engine name (its file
  name for a model no engine uses). `/steer` alone lists the
  model's directions with the loaded one starred; `/steer <name> [scale]`
  switches to another one on the running model, and a bare `/steer <scale>`
  needs a name when the model has more than one.

- **Steering lives in profiles.** A profile pairs a direction with its
  `recommendedModel` through `"steering": {"direction", "ffn", "attn",
  "from"}` (`ffn` 1.0 and `attn` 0.0 when absent), applied when that engine is
  the one selected unless `--dir-steering` names another.
### Removed

- **DeepSeek.** DeepSeek V4 Flash, V4 Pro and V4.1 are no longer supported,
  together with the DSML tool-call syntax, the ds4 engine (C and Rust), the
  `ds4-plugin` process that 7.1.1 used for them on Apple silicon, and the
  `.ds4.kv` / `.ds41.kv` session families. A DeepSeek GGUF given with `-m` no
  longer loads. Existing transcripts stay on disk untouched.
- **Qwen3.8-Flash-Next and the older Qwen manifests.** Qwen4 replaces them.
- **Linux and Windows release builds.** v8 is released for macOS only: the
  release carries no Linux or Windows archives, and CI no longer builds or
  tests either platform. The platform code below stays in the tree, unsupported.

- **The settings that only the ds4 C engine read.** With the C engine gone
  they parsed and did nothing. They are now refused as unknown options: `--mtp-model`,
  `--mtp-draft`, `--mtp-margin`, `--mtp-confidence`, `--mtp-strict`,
  `--quality`, `--warm-weights`, `--ssd-streaming` and the
  `--ssd-streaming-*` options, `--simulate-used-memory`, `--gpu-vram` and
  `--gpu-devices`. `--mtp` and `--mtp-off` stay: they switch the Inkling
  engines' DSpark drafter. The SSD-streaming footer marker went with them.

- **`--shared-engine`.** The shared host ran on the C engine's shared model and
  could host only the echo stub without it. The flag and its companions
  (`--max-sessions`, `--idle-reclaim-secs`, `--session-ctx-size`,
  `--kv-budget-bytes`) are refused as unknown options, and `plank serve`
  always serves one engine to one client at a time. `/info` no longer carries
  a shared-status block; a client still accepts one from an older server.

## [7.0.0] - 2026-10-07

The Gemma release: plank runs a model family on an engine of its own, in
Rust, with no C and no macOS requirement. Gemma 4 E4B is a 5 GB download
that does real agent work on a laptop, which is a different machine from the
96 GB Mac every earlier family needed.

### Added

- **Gemma 4 runs as plank's agent model.** `plank --model gemma4-e4b` (Gemma
  4 E4B instruct, ~5 GB) and `--model gemma4-12b` (12B QAT, ~7 GB) are
  catalog engines, and any Gemma 4 GGUF loads by path. They run on
  `crates/gemma-engine`, a native candle engine: Metal on a Mac, the CPU
  elsewhere, and a build without `refs/ds4` (or with `PLANK_NO_DS4=1`) still
  does real inference. The chat format follows the GGUF's own template, tools
  are declared in Gemma's native syntax from the same table as the DSML
  prompt, the model's `<|tool_call>` dialect is parsed and bannered, and its
  thought channel renders as thinking. Sessions are their own family
  (`.gemma.kv`). The KV truncates exactly at any token, so a divergent prompt
  reuses everything up to the first difference, and sidechains need no fork
  snapshots. Vision, speculative decoding and the System-1 gate are not
  there yet. See `docs/GEMMA.md`.
- **Gemma sizes its context from the RAM.** With no `-c`, the window is the
  largest whose KV fits a third of memory, between 8,192 tokens and the
  model's trained length, and the choice is printed at startup.
- **An engine menu at launch.** When the selected engine is missing and plank
  runs on a terminal without `--model`, a menu lists every engine, with the
  ones this machine cannot run dimmed and explained (RAM, free disk, build
  support). The pick downloads through the background helper behind a wait
  screen, is installed on success and written to `engine.model` without
  touching the rest of `settings.json`. `--pick-engine` forces the menu and
  `/engines` restarts into it, resuming the session when the new engine's
  family has its transcript.
- **Faster, authenticated model downloads.** With `HF_API_KEY` set, Hugging
  Face requests authenticate and fetch four ranges in parallel, with a resume
  sidecar and a full hash at the end.
- **Steering an engine.** A local engine can bundle a steering vector;
  `--dir-steering-from user` (the default) keeps the system prompt unsteered
  and arms the FFN edit before the first user message; `/steer` retargets the
  FFN scale mid-session.
- **`--hooks on|off` and `--tools on|off`** run plank with no hooks, or with
  no tools at all; `--minimal-prompt` implies both off.
- **Unnamed sub-agents are named after fictional agents** (bond, hunt,
  mulder, ...) instead of the NATO alphabet.
- **A profile can bring its own status verbs.** `verbs` replaces plank's
  vocabulary and `additionalVerbs` adds to it; the two are mutually exclusive,
  and a manifest declaring both warns and keeps plank's verbs. Either is a list
  used for every phase, or an object keyed by `thinking`, `generating`, `tool`,
  `prefill` and `fun`, where a phase left out keeps its built-in pool. Malformed
  entries warn and are skipped. `--dump-profiles` shows the per-phase counts.
  The published d3v1l (devilish), HAL (mechanical) and the EAP (poetic)
  profiles now replace the verbs with their own.

### Changed

- **`tdk` renders Gemma tool calls.** `trace-stream` 0.1.8 adds the Gemma
  parser and `StreamRenderer::set_gemma_opener`, which lets a renderer that
  does not know its dialect adopt Gemma stanzas at the opener; tdk 0.7.0
  turns it on.
- A profile recommendation that is passed over (not an engine, or not
  installed) prints its startup line in yellow on a terminal.


### Fixed

- **An edit whose `old` carries `read`'s line numbers now applies.** Small
  models copy the `N ` prefixes from `read` output into `old` and `new`, so
  the match always failed with a bare `anchor not found`. After an exact miss,
  an `old` whose every line carries consecutive prefixes is retried without
  them, still requiring a unique match, and the result says so.
- **A tool result too big for the window is spilled, not inlined.** The spill
  threshold was sized for a 1M-token context, so a 300 KB read went inline on
  a 32K Gemma window and the next pass failed. It is now capped at half the
  free context, and a result that alone fills more than half the window is
  spilled in place before the next pass.
- **A malformed tool call repeated verbatim now ends the turn.** A pass whose
  tool call fails to parse never reached the loop guard, so a model sending
  the same malformed call over and over was never stopped; one session ran
  256 such passes in 22 minutes. Three identical failed passes in a row now
  end the turn, with a loop dump, in both the TUI and the plain REPL.
- **Tool calls whose inner tags lost the DSML marker now run.** Inside a
  correctly opened stanza, `<invoke>`, `<parameter>`, `</invoke>` and
  `</tool_calls>` without the marker are read as the marked forms, with a
  tool banner as usual (`trace-stream` 0.1.8).
- **Re-reading a chunk already on screen no longer re-sends it.** A `read` or
  `more` whose exact output is still in the conversation returns its header
  and one line naming where the unread part starts, instead of the same
  lines again. A looping model copying its own last pass used to get the
  same 500 lines four times before the loop guard refused the call.
- **A refusal trip removes the copied reasoning.** When the loop guard ends a
  turn because the model re-issued the same refused calls, the reasoning of
  those identical passes is replaced by the stopped-reasoning stub, so
  "keep going" no longer resumes from a context that ends in copies of the
  plan that looped.
- **A profile is no longer told it is a ds4-agent coding assistant.** The C's
  default `-sys` line was appended after a profile's prompt and repeated in
  every reminder, contradicting the profile's own identity. Under a profile
  the default is dropped; a `-sys` you pass is kept.


## [6.2.0] - 2026-09-30

The blocking-frame release: a WASM component can now take over the screen
inside a tool call, edit something, and hand the session back, which is what
turns a spreadsheet into something the user edits rather than something the
model describes.

### Added

- **A tool call can open a real editor and wait for it.** A WASM component with
  a `frame` surface can borrow the whole TUI from inside a tool dispatch, run
  modally like the `ask` panel, and give the session back when it closes. The
  call reports what happened in its own result rather than through a deferred
  notice, so the model learns the outcome at the point it asked. Refusals are
  explicit: outside the TUI, inside a sub-agent, on a remote-driven turn, with
  another editor already open, or when the component is not loaded, has no
  `frame` surface, is a screensaver, or lacks the `fs` grant.
- **`edit_csv`, which opens a CSV for the user and reports what changed.**
  Behind the `files` capability: the model names a file, the user edits it in a
  real table with column separators, and the tool result carries the counts. A
  bridged row delete asks first, and a rewrite that changes no rows says so
  rather than reading as no change at all.
- **Grids: an MCP server's data, edited in a frame and written back.** A
  profile may route a server's `plank-frame://` resources to a component. Plank
  strips them out before the model sees them, stages them on the component's
  RAM disk, opens the frame, and writes the saved result back to the server
  itself. Grids keep their shape and their name across the round trip.
- **A profile's bundled components are offered for trust at launch.** Only the
  running profile's own component, and only when new, changed or widened: a Not
  now / Trust panel in the TUI, `[y/N]` on a terminal stdin. Every other
  component still waits for a typed `/plugins trust <id>`.
- **Per-profile memory.** Memory is filed against the running profile instead
  of everything landing in one global pile.
- **A tool component can edit the one file a call names**, behind the `files`
  grant, with containment re-checked immediately before the write rather than
  only before the edit.
- **`--dump-profiles` and `--dump-engines`**, which print what plank resolved.
- **`--fake-gpu`**, which reproduces the GPU-yield KV-cache behaviour without a
  model, keying its fake checkpoints in their own namespace so a real cache is
  never touched.

### Changed

- **The spinner verb's animation now follows the phase, not just its wording.**
  Prefill sweeps fast and left-to-right, generation and thinking keep the
  established slow right-to-left sweep, and a running tool stops the travel
  altogether: the whole word pulses on a two-second sine, because a dispatch
  produces nothing token by token and nothing should look like it is moving
  along the text. Reduced motion holds the verb at its resting colour.
- **The idle window title ends in a blinking block.** `Plank - READY` followed
  by a cursor blinking at the Commodore 64's own rate: its KERNAL inverted the
  cursor every 20 frames, 400ms on a PAL machine. The log icon is gone, and
  both the idle and the launch title take the running profile's name, so a
  profile no longer loads as itself and goes ready as Plank. Reduced motion
  holds the block lit.
- **The masthead names the running model.**
- **A profile's shimmer sweeps toward its own secondary colour**, so a profile
  with a red accent no longer shimmers green. The accent is the colour that
  travels and the secondary is what it travels over; chatbgt takes a white
  accent with its blue as the shimmer.
- **A remote is told its lines are waiting** while a frame is open, instead of
  them queueing silently.

### Fixed

- **The report panel scrolls with the wheel and the arrows.** The `!!` output
  panel, and every other report panel, only ever answered PageUp/PageDown: the
  wheel handlers carried no guard for an open panel, so a wheel gesture scrolled
  the output log hidden behind it and nothing visible moved.
- **Reduced motion leaves the verb completely still.** The sweep rests its
  highlight one column clear of the word while the highlight is two columns
  wide, so a frozen clock left the first or last character permanently tinted.
- **A grid never opens over, or is replaced under, an open frame**, its notice
  comes before the next prompt, and the write-back never freezes the UI.
- **A refused `edit_csv` directive no longer leaks into a later open**, and the
  summary's cost is bounded and gated to tool-invoked edits.
- **`call_tool_direct` reaches a write-back tool the server hides.**
- **The running profile's bundled component beats a scanned plugin** of the
  same id.
- **The input ghost stays lit over a memory pass**, background jobs get one
  console window each, and the clock stays live while a tool runs.
- **No dead quit path**, `/btw` waits out a write-back, and notices lead the
  whole prompt run.
- **Remote slash commands refuse editors too**, and there is no spin after a
  give-back.
- **A trapping `tool_resume` goes to the error log rather than stderr**, and
  its trap log is hermetic.
- **The temp-file symlink hole in the `files` grant is closed**, and `files` is
  wired rather than unwired.

## [6.1.2] - 2026-09-28

### Added

- **GPU requests survive pipes.** Every `bash` job and every `!`/`!!` escape also gets `PLANK_GPU_YIELD_FILE`, a fresh signal-file path per run in a private directory under the system temp dir. A command that writes one line there asks for the GPU whatever its exit status, so `mex x.md 2>&1 | tail -20`, whose status is `tail`'s 0, now cycles too (mex 0.2.4 uses the file). The exit-75-plus-marker rule still works. The file is deleted after it is read, and a background job's at reap, since background jobs still never cycle.
- **The model can suspend itself for a GPU command.** A `bash` call with `suspend_model="true"` makes plank unload the local model before the command runs and reload it after, restoring the KV cache, with no failed first run. The parameter is not in the trained bash schema, which stays identical to the reference; a short note after plank's tool guidance teaches it, only when a local model is loaded. It counts toward the two cycles per turn, and when it cannot apply (no local model, a command ending in `&`, the cap reached) the command runs normally and its result says why.

### Fixed

- **The GPU hand-off works with mex.** mex 0.2.4 stops a post conversion with
  exit 75 before uploading, and writes `PLANK_GPU_YIELD_FILE`, so plank's cycle
  fires even when the command is piped (`mex post.md 2>&1 | tail`). With 6.1.0
  and mex 0.2.3 the illustration failed quietly and the cycle never started.

## [6.1.0] - 2026-09-28

### Added

- **Commands that need the GPU get it.** A `bash` command that exits 75 and prints a line starting with `GPU not available` makes plank unload its local model, run the command once more, then reload the model and restore the KV cache, so the conversation continues without a re-prefill. Every `bash` job sees `PLANK_GPU_YIELD=1`, and so do the `!` and `!!` shell escapes, which get the same cycle (one per escape, the second run's output shown and recorded). Background jobs are not covered.
- **A profile may recommend a model.** `recommendedModel` in the `profile` block names an engine that `--profile` runs use ahead of `engine.model`, but only when its main file is already on disk; `--model` still wins and nothing is downloaded.
- **A local engine role may name a `url`.** In `~/.plank/engines.local.json` a
  role with a `path` can add an `https://` `url` (a Hugging Face `/blob/` page
  is accepted) that plank offers to download into that path when the file is
  missing; the role stays unmanaged and is never upgraded.
- **Engines come from an `engines.json` catalog.** A named *engine* is a main
  model plus its optional `mtp` and `vision` companions. The catalog ships
  compiled in, is refreshed from the repository at most once a day, and can
  be extended or overridden by `~/.plank/engines.local.json`, the only layer
  allowed to point a role at a local `path`. The built-in engines are
  `ds4vision` (the default: DeepSeek V4 Flash with its drafter and vision
  encoder), `ds41` and `qwen`. Upgrade checks and first-run downloads are per
  engine.
- **`--model <name|path>` picks an engine or a file.** An engine name selects
  that engine with all its companions; anything else is read as a path.
  `--model:<name>` insists on an engine name and errors on anything else, for
  scripts that must never fall back to a path. `engine.model` in
  `settings.json` takes the same values.

### Removed

- **`--qwen`.** Use `--model qwen`; the old flag now fails with that hint.

### Changed

- **`/stats` labels.** The rows read `↑ input/prefill` and `↓ output/generated`,
  with the arrows the status bar already used.
- **Breaking: the model files under `~/.plank` are renamed, one way.** At
  the first launch of this release, `ds4flash.gguf`, `ds4flash.vision.gguf`
  and `ds4flash.dspark.gguf` become `ds4vision.gguf`, `ds4vision.vision.gguf`
  and `ds4vision.mtp.gguf`, the `ds41flash.*` files become `ds41.*`, the
  `*.manifest` install records move to `~/.plank/engines/<engine>.installed.json`,
  and staged downloads move to `~/.plank/staging/<engine>/`. The general
  shape is `~/.plank/<engine>[.mtp|.vision].gguf`. Nothing is re-downloaded,
  but an **older plank release sharing the same `~/.plank` will no longer find
  its model** and will offer to download it again. A config that still names
  `~/.plank/ds4flash.gguf` or `~/.plank/ds41flash.gguf` keeps working and
  prints one line naming the engine to use instead.
- **Breaking: a bare `--model PATH` gets no companions, unless it is a
  managed engine's main.** A path to a managed engine's main file, under any
  name (a symlink or hard link included), selects that engine with all its
  companions. A `.ggd` delta whose base is a managed engine's main inherits
  that engine's drafter and vision encoder, so an abliterated V4 delta still
  gets both, while the patched clone itself is never upgraded or
  re-downloaded. Any other path, or a delta on any other base, is loaded on
  its own: no drafter and no vision encoder are looked up beside it, so a
  DeepSeek model given this way runs without speculative decoding unless
  `--mtp-model` names a drafter. To keep a custom file's companions, declare
  it as a local engine with `path` entries in `~/.plank/engines.local.json`.

- **`--profile` runs on a Qwen model.** The profile's prompt replaces the
  Qwen prompt the way it replaces the DeepSeek one, and
  `{{plank:tool-protocol}}` expands to the Qwen Tools section: the `<tools>`
  fence with the allowed builtins, native extras and MCP/WASM schemas, then
  the Qwen call format. Previously plank refused to start.

## [6.0.0] - 2026-09-27

### Added

- **`--profile <name>` launches plank as a named agent declared in a
  plugin's `profile` block**, with its own system prompt, builtin-tool
  allow-list, settings layer and banner logo, display name and accent; see
  `docs/PROFILES.md` for the manifest reference and `examples/profiles/chatbgt`
  for a worked example. `/plugins` marks the plugins `--profile` accepts, and
  startup warns when a profile prompt has no `{{plank:tool-protocol}}` token.
- **Profiles choose their launch-folder context.** Two optional `profile`
  fields, both `false` by default: `folderContext` (the git status block and
  `<folder>/.plank/MEMORY.md`) and `agentsMd` (reading `AGENTS.md` and
  `AGENTS.local.md`, the launch offer to generate one, and `CLAUDE.md`
  linking). A mail agent launched from a code checkout is no longer told
  about the checkout or offered an `AGENTS.md`; plain plank is unchanged.
- **`--profile` takes a path or `owner/repo:folder`.** A profile that is not
  installed yet is fetched from a local directory or one folder of a GitHub
  repository, installed after asking, and launched:
  `plank --profile aovestdipaperino/plank-profiles:HAL`. The install records
  its source, so the same command launches the installed copy from then on.
  If the source's manifest declares a higher `version`, read with one small
  request instead of a download, plank offers to update the installed copy
  first; otherwise nothing is fetched.
- **`/edit-profile` edits the running profile.** The manifest, prompt and any
  `settings.json` or `.mcp.json` open as one buffer in the built-in editor,
  under a header naming where each field comes from. A save is validated as a
  whole before anything is written, then offers to restart plank on the same
  session so the edit takes effect.
- **`/install-profile <url|owner/repo|path> [name] [--force]` installs a
  profile** from a git repository, a marketplace repository, a `.tar.gz` or a
  local directory into `~/.plank/profiles/<name>/`, a root that only
  `--profile` reads — installing a profile adds nothing to an ordinary
  session. Refused when the manifest declares no `profile` block or its
  `systemPrompt` is missing or blank, so a broken profile is caught at install
  time rather than at the launch the design makes fatal. Both manifest
  spellings are now accepted by installation, which also makes a plank-spelling
  plugin fetchable by `/install-claude-plugin` for the first time. HAL, a mail
  profile over one Outlook mailbox, is published in
  `aovestdipaperino/plank-profiles`; its mail tools come from Softeria's
  `ms-365-mcp-server`, limited to mail tools so it can read and tidy mail but
  cannot send or delete it. `--profile` is refused on a Qwen model, whose prompt is built
  separately and would ignore the profile's own.
- **`/memory calibrate [N]` and `memory.gateBias`.** The System-1 memory gate
  always shows "yes" as answer A, and a model that leans toward a letter for
  its own sake reads more "yes" than a span deserves, while its letter mass
  still looks healthy. `/memory calibrate` asks the gate's question about up
  to N saved turns (default 20) of the loaded family twice, the second time
  with yes and no swapped, and reports the mean letter bias, its standard
  error, how many verdicts it flips at the current `gatePercent`, and a
  suggested `memory.gateBias.<family>` (`ds4`, `ds41`, `qwen`) in percentage
  points, which the live gate adds to `gatePercent`. It runs offline rather
  than in the gate because on DeepSeek the second ask re-prefills the span.
  Nothing is written; the suggestion is copied into `settings.json` by hand.

### Removed

- **`--plugin-dir`.** Plugins load from `~/.plank/plugins/claude`,
  `~/.plank/plugins/dev` and `./.plank/plugins` only; put a plugin under
  development in `./.plank/plugins/`. A profile that used to be launched with
  `--plugin-dir <dir> --profile <name>` is launched with `--profile <dir>`.

### Fixed

- **`docs/MEMORY.md` had `memory.gatePercent` backwards.** It said a "yes"
  above the threshold rejects the span; it is what lets the pass run.

### Changed

- **A prompt suggestion always runs before a queued memory pass.** The idle
  moment used to hand the slot to a memory job that had waited
  `suggestions.memoryStarvationSeconds` (300s), even with a suggestion
  pending, so the ghost text could arrive after a memory pass instead of
  right after the answer. That window is gone, and so is the setting: a
  suggestion is queued once per turn and clears when it runs, so the memory
  pass takes the next quiet moment and cannot be starved. A settings file
  that still carries the key loads unchanged.

- **`memory.minTurnSeconds` now defaults to 30** (was 120). Two minutes kept
  most ordinary exchanges from ever reaching the extraction pass; thirty
  seconds still skips the quick back-and-forth while letting a real turn of
  work be read. A short turn still defers its span rather than discarding it.

- **`turbo-debug-console` is now `tdk`.** The external debug console plank
  mirrors its raw model stream to was renamed upstream, so the install lines,
  the repository link, the binary name and every mention in the docs and the
  `--debug` help follow it: `brew install aovestdipaperino/tap/tdk`,
  `cargo install tdk`, then `tdk`. Nothing about the protocol or the port
  changed, and the `turbo-debug-client` crate plank links against keeps its
  name. Entries below this one predate the rename and are left as they were.

## [5.3.0] - 2026-09-23

### Added

- **System-1 typed decisions (`Engine::decide`).** A typed, probabilistic
  answer out of the model with **zero generated tokens**: the state and a short
  question suffix are prefilled, and the logprobs of pre-tokenized answer
  letters are read directly. No sampling loop at all, and roughly the cost
  of the suffix alone, because the live session's KV already holds the
  conversation. `decide.rs` is the pure layer (max-shifted softmax over the
  letters, an abstention floor, a letter-mass floor, and the mapping from the
  winning index back onto a caller's enum); `ds4engine` implements it on a
  **dedicated decision session**, never the live turn session, so it sits
  outside the KV-cache discipline entirely. One question per call: branching
  several questions off one prefill by rewinding is unsound on DeepSeek, where
  `ds4_session_rewind` clears `checkpoint_valid` and the next eval refuses.
  The code carries the correct way to batch if it is ever wanted.
- **A content gate in front of the memory extraction pass** (`memory.gate`,
  default **off**). The pass costs a KV snapshot, a prefill, a generation and a
  restore, and most turns hold nothing durable, so most of that is spent to be
  told there was nothing to write down. The gate asks one boolean first and
  skips the pass on a confident no. Every uncertain outcome runs the pass: no
  capability, an engine error, or an abstention all mean "extract anyway", so
  the gate can never be the reason a memory is lost. `memory.gatePercent`
  (default 60) is the threshold; `memory.heldSpanCap` (default 0) decides
  whether a rejected span is retired at once or held to be re-judged as part of
  a larger one.
- **Predictive prompt suggestions in the TUI** (`suggestions.enabled`, default
  **on**). After a turn, a short sidechain generation guesses the next thing
  you are likely to type and shows it as dim ghost text: **Tab** or **Right**
  places it in the buffer to edit, **Enter** sends it, any other key dismisses
  it. It rides the warm KV the way the memory pass does, runs on a worker
  thread through a shared quiet-pass path, and is **skipped when the KV would
  rebuild from zero**, which is what makes it affordable on by default. A
  suggestion never reaches the command dispatcher or a shell: a leading `/` or
  `!` is rejected outright, because Enter over a placed suggestion submits
  immediately. `suggestions.maxTokens` (160) bounds the generation and
  `suggestions.memoryStarvationSeconds` (300) stops a fast back-and-forth from
  locking the memory pass out of the idle slot.
- **`memory.minTurnSeconds`** (default 120). A turn shorter than this does not
  trigger the extraction pass. The short turn's span is **deferred, not
  discarded**, so nothing said to the model is lost to the gate.
- **`PLANK_SUGGEST_DEBUG` and `PLANK_DECIDE_DEBUG`.** The first prints a
  suggestion's raw reply before sanitizing, the second prints a decision's
  letter mass and logprobs. Both exist because these features fail silently by
  construction: without them, "the model returned nothing" and "the sanitizer
  rejected everything" look identical from outside.

### Changed

- **The idle moment is now shared.** A pending prompt suggestion takes it ahead
  of a queued memory job, because a suggestion is worthless once you start
  typing while a memory pass is explicitly allowed to defer. The starvation
  window above bounds that.
- **The cursor stays green during a quiet background pass.** Prompt prediction
  and the memory pass are not turns you asked for, and a keystroke during one
  interrupts it rather than queueing behind it, so painting the prompt red said
  "wait for me" about work you never started.

### Fixed

- **Ctrl-D on an empty prompt during the memory pass quits.** It was being
  dropped by the busy UI loop. Mid-turn Ctrl-D stays inert.

## [5.2.1] - 2026-09-18

Beta channel opened on the 5.2 series. No functional change against 5.2.0.

## [5.2.0] - 2026-09-18

### Added

- **`/stats`, an activity report.** A GitHub-style heatmap in theme-green
  shades plus eight headline figures, computed from the per-session metadata
  cache `/insights` already maintains and shown in the existing dismissable
  panel. Re-issuing the command cycles the range. Token counts are approximate,
  transcript bytes over four, and say so; two figures are named for exactly
  what they count, days started and longest span.
- **A benchmarking harness.** `bench/bench-matrix.sh` and its report script,
  plus the agent-side support they needed: a guard hard stop recorded on the
  agent, `-p "/init"` running the real `/init`, and a guard-stopped headless
  run exiting 3.

## [5.1.10] - 2026-09-16

### Added

- **`--show-memory-stats`.** Off by default: the rule below the prompt stays
  plain while the memory pass takes notes, and the footer's `✍️` is its only
  trace. On, the pass's prefill and generation figures float on the rule like
  a turn's do.

### Fixed

- **The rule below the prompt is plain again at idle.** The figures a turn
  floated there are cleared when the worker ends, and the row is rewritten
  whole rather than left to the frame diff: a label glyph the terminal draws
  wider than the renderer measures used to leave a blank notch in the rule
  where the figures had been. Only that row is repainted, so nothing flickers.

## [5.1.9] - 2026-09-16

### Changed

- **The memory extraction pass no longer holds the prompt.** A turn end now
  only snapshots the new part of the conversation into a queue; the reading
  happens at the next idle moment, on a worker with the screen live. Typing a
  prompt while notes are being taken interrupts the pass, puts the job back on
  the queue and starts your turn at once. In the TUI the pass used to run on
  the UI thread after the worker was joined, so nothing repainted and no key
  was read until it finished. An interrupted turn queues nothing, and the
  Stop hooks now fire after the snapshot, right before the prompt comes back.
- **An interrupted pass resumes where it stopped.** The pass prefills its
  prompt first, snapshots that KV into the job, then generates; an interrupt,
  including one mid-prefill, keeps the snapshot and the retry continues from
  it instead of prefilling from zero.
- **What a pass shows.** One `✍️` per queued span in the footer, in place of
  the state word, and one dim `memory completed in <elapsed>` line on success
  with the change summary when it wrote something. No window title change, no
  progress line, no `no usable verdicts` notice, and the pass's own JSON reply
  is never rendered into the log.
- **Transient figures move to the rule below the prompt.** Prefill and
  generation tokens and rates, the MTP per-step figures and the memory pass's
  numbers now float at the right end of the rule under the prompt, the way the
  session name floats on the rule above it, so the status bar holds still. The
  line pinned under the output keeps only the throbber, the verb and the
  clock; the footer's MTP slot shows the mark alone.

### Removed

- **The loop-guard and micro-compaction footer icons**, with the wastebasket
  double-click. `/loopguard` and `/mc` remain the way to read and flip both.
- **The footer's `idle` state word.** The prompt caret already says so.

## [5.1.8] - 2026-09-16

### Added

- **A short system-prompt reminder, on by default.** Every 50K tokens plank
  re-injects a reminder of the system prompt so a long session does not drift.
  It used to be the whole tools prompt, several thousand tokens prefilled once
  and then held in context for good. The new `context.shortReminder` (default
  `true`) sends only the tool-call syntax in the model's dialect, the roster
  of tool names, and one line saying the original prompt still applies, a few
  hundred tokens. `"context": {"shortReminder": false}` restores the full
  reminder, byte-identical to the C reference, so the two can be compared
  with one setting.

### Fixed

- **`bash_status` honours `refresh_sec`.** The port passed the tool's *stop*
  flag where the C passes its *wait* flag, so every `bash_status` returned at
  once and a model asking for `refresh_sec=300` polled in a tight loop, one
  generation per poll. It now mirrors the C: `refresh_sec` defaults to `0` and
  the call returns immediately without it, a positive value waits up to that
  long for the job to finish, and `bash_stop` always waits at least a second
  so its observation reflects the kill.
- **Sub-agent debug windows are named after the roster.** A sidechain's
  console window is `plank:<session>:<label>` (`alpha`, `reviewer`), the same
  name its roster row shows, instead of `subagent-<n>`; the ordinal remains
  only as the fallback for a sidechain with no label, and a late console's
  `/repro` replay reopens the labelled window.

### Changed

- **Finished agents stay off the roster.** A completed run's row still leaves
  the roster a minute after it ends, but stepping back in with `←` or Tab no
  longer brings every expired row back, and `↑`/`↓` step over hidden runs.
  Only the row under the cursor is exempt, so nothing vanishes mid-read. The
  roster shows what is running; a finished agent's full stream is the debug
  console's job.
- **A 🐞 in the status line while a debug console is connected.** Keyed on the
  live connection, not on `--debug`: the switch alone shows nothing, a console
  that answered the dial does.

## [5.1.7] - 2026-09-16

### Changed

- **The extraction pass is on by default.** `memory.autoExtract` now defaults
  to `true`, so a fresh install gets self-maintaining memory without touching
  `settings.json`. The cost is unchanged and worth knowing: the pass runs
  synchronously after each tool-free answer and buys a KV snapshot, a prefill
  and a generation. `memory.extractEveryNTurns` thins it, and
  `"memory": {"autoExtract": false}` restores the 5.1.6 behaviour.
- **TUI report panels close cleanly, `/jobs` auto-dismisses, and the task
  counter is clickable.** Landed alongside this beta in `e90a17e`.

## [5.1.6] - 2026-09-16

### Added

- **Memory maintains itself.** The model gains `remember` and `forget` tools,
  gated on `tools.remember`, whose writes land in the memory files on disk and
  join the context at the next session start, so nothing rewrites the cached
  prompt mid-session. Entries carry a `[type]` tag (`user`, `feedback`,
  `project`, `reference`; untagged legacy lines read as `project`), an advisory
  `MEMORY.md.meta.json` sidecar tracks per-entry usage and pin state, and each
  type has its own byte budget for what renders, evicting pinned last, then
  least used, then least recent, with the newest entry winning a full tie. An
  optional extraction pass (`memory.autoExtract`, off by default because it
  costs a generation and a KV snapshot after each answer;
  `memory.extractEveryNTurns` thins it) reads only the part of the transcript
  it has not seen, asks for ADD/UPDATE/DELETE/USED verdicts as a single
  tool-free generation, and applies them through one audited, atomic write
  path. `/forget <pattern>` previews and confirms before deleting, `/memory log`
  reads the audit log at `~/.plank/memory-log.jsonl`, and every memory file is
  written atomically. Design and failure modes in `docs/MEMORY.md`.
- **`--ui chart` and `--ui quiet` show a live running time.** The chart gains a
  dim `elapsed 12.4s` footer under the panels, updated with every repaint:
  throughput says how fast the model is going, never how long you have been
  waiting, and the pre-sample "prefilling" note was the only thing that ever
  answered that. Quiet's clock ticks in place at the end of its single line and
  leaves its last reading there, so a finished run reads `Prompting. Started
  working... 12.4s done.` It repaints with backspaces and so runs only on a
  terminal; a redirected run captures the same clean line it always did.

## [5.1.5] - 2026-09-15

### Added

- **A headless `-p` run says how long it took.** `plank -p ...` under `--ui
  console`, `chart` or `quiet` now closes with `total time: 8.4s` on stderr,
  measured from the agent being built (model load and warm included) to after
  the session is saved. Stderr keeps stdout exactly as it was for anything
  piping the reply, and leaves `--ui chart`'s chart and `--ui quiet`'s single
  line of notes alone. The interactive front ends already reported the same
  wall clock through their end-of-session stats; only the one-shot had nothing.

### Fixed

- **The bash sandbox no longer breaks cargo, npm and go.** Package-manager and
  compiler caches (`~/.cargo/registry`, `~/.cargo/git`, the rustup download
  dirs, `~/.npm/_cacache`, the Go module cache, `~/.cache`,
  `~/Library/Caches`) are writable by default: building the project the model
  was pointed at is part of what it was told to do, and a build that has to
  fetch a dependency writes there rather than into the project. Previously any
  such write failed with a bare `Operation not permitted`, which looked like a
  filesystem problem rather than a sandbox denial — `cargo build` worked only
  as long as every dependency was already cached.
- The `[sandbox blocked: ...]` hint pointed at `.plank/sandbox.json` for adding
  a `writablePaths` entry, but a project-scoped sandbox file may only *tighten*
  the policy, so following the hint did nothing. It now names
  `~/.plank/sandbox.json` and says why.

### Changed

- **`/init` runs with the loop guards suspended.** Its phases re-read and
  re-survey the same tree by design — the interview, the `task` survey and the
  write all revisit it — which is exactly the shape the tool-call guard refuses,
  so a turn the user asked for was being blocked mid-phase for following its own
  prompt. The suspension is a scope (`settings::suspend_loop_guards`), so the
  guards come back even when the turn fails, and it loses to an explicit
  `/loopguard`: a user who typed one said something about this session that a
  canned prompt does not get to overrule. No other command suspends them.
- **The `~/.plank` write prompt generalised to protected roots.** Directories on
  the user's `PATH` — `~/.cargo/bin`, `~/.local/bin`, `/usr/local/bin` — join
  `~/.plank` as withheld-by-default and granted per command or per session
  through the same prompt, because a binary installed there is one the user
  later runs. This is why the cache grant above names `~/.cargo/registry` and
  `~/.cargo/git` rather than `~/.cargo`, which would carry `bin` with it. So
  `cargo install --path .` now asks instead of failing, and is recognised as
  naming `~/.cargo/bin` even though the command never spells the path (unless
  `--root` redirects it somewhere already writable).

## [5.1.4] - 2026-09-15

### Changed

- **`--non-interactive` is now `--ui MODE`.** The front end is chosen by one
  flag with three values: `tui` (the default — the full interactive UI, or the
  plain REPL when either end is piped), `console` (exactly what
  `--non-interactive` did: one prompt and exit with `-p`, the stdin protocol
  without one) and `chart`, a headless one-shot that swallows the turn's stdout
  and prints nothing but the `/toks` throughput chart for what it just
  generated — for measuring the engine rather than reading the reply. The chart is
  live: it is repainted in place a few times a second while the turn runs, so
  the lines grow as the model generates instead of appearing only at the end,
  and before the first sample lands the frame is a `prefilling...` note rather
  than a blank screen. Piped, it prints the final report once. `quiet` is
  the smallest of them: it prints `Prompting. ` when the turn begins,
  `Started working... ` when generation starts (read off the first prefill
  sample, the handover into decoding) and `done.` at the end — one line, for a
  script or a person who only wants to see that the run is alive and then that
  it finished. `chart` and `quiet`
  need a `-p` prompt and refuse to start without one. `--non-interactive` is
  gone rather than kept as an alias; scripts need `--ui console`.

### Added

- **Qwen3.8-Flash-Next is served again, by every build.** Upstream merged
  Qwen3.8 Flash Next and now publishes the weights itself, so the family, the
  `--qwen` flag, the `<tool_call>` dialect, the `.qwn.kv` transcript extension
  and the `qwen` artifact set all return. The off-by-default `qwen` cargo
  feature is removed rather than defaulted on: it existed to keep a model this
  build could not honestly serve out of the default build, and nothing is left
  to gate. Its two C-parity tests consequently run on every build.
- **Qwen is downloadable.** `qwen.manifest` tracks the Q4 build from the
  official release repository and an `mmproj` vision encoder, so `--qwen`
  without the weights offers a download like any other set instead of
  requiring a hand-made symlink.

### Changed

- **Qwen's PLE sidecar is gone.** Upstream now ships the BF16 n-grams and the
  MTP block inside the main GGUF, so `~/.plank/qwen.mtp.gguf`, the `mtp`
  artifact kind and the companion `--qwen` used to fill in are all removed.
  `--mtp` speculates off the embedded block with no companion file.

### Fixed

- **`--qwen` could never load.** SSD streaming was auto-enabled for Qwen, and
  the engine refuses to open a Qwen checkpoint with it on. The heuristic also
  weighs the GGUF on disk against the resident budget, and a Qwen GGUF is
  mostly n-grams the engine leaves on disk — 165 GiB on disk against 69.7 GiB
  resident — so it fired on every machine. It is now skipped for Qwen.

### Known limitations

- Qwen runs text-only in plank: the vision encoder is installed but never
  passed to the engine, so `view_image` is refused.

## [5.1.3] - 2026-09-14

### Changed

- **The no-progress budget is opt-in.** The turn-scale rung that stops a
  generation after 32 KiB of output with no observed file change now sits
  behind its own setting, `tools.noProgressGuard`, which defaults to off and
  is ANDed with `tools.loopGuards`. The budget measures output volume, so a
  long read-only investigation — a turn that reads, searches and builds its
  way to an answer without writing anything — was a legitimate turn it
  stopped anyway. Every other loop guard is unchanged and still on by
  default; set `"tools": {"noProgressGuard": true}` to get the old
  behaviour back.

### Fixed

- **Two parameters fused into one tag pair are rejected instead of silently
  merged.** When the model closes a parameter with a tag that carries the next
  parameter's attributes — `</｜DSML｜parameter name="path" string="true">`, the
  `/` being all that separates it from an opener — that is not a close tag, so
  the value used to run on to the next one: the first parameter came out
  carrying the markup, the second vanished, and the tool was dispatched with a
  corrupted argument and a missing one. In `repro-loop-1789365915.md` a
  `search` got a garbage `query` and no `path` at all, and the model read the
  empty result as search ignoring the root folder. It is now a retryable tool
  error naming both tags to write instead. A bare word where an attribute
  would go (`</｜DSML｜parameter x>`) is unaffected and stays value text.

- **A V4.1 stanza is recognized without being told the model first.** The
  dialect was fixed at renderer construction from the model name, so every
  consumer that has no model name — `turbo-debug-console`, which renders bytes
  off a socket, and transcript replay, which may hold either dialect — read a
  V4.1 stanza with V4's tag table: the opener never matched, the markup
  streamed to the screen as prose and the calls were dropped. Both stanza
  openers are now matched at once and the dialect the opener was spelled in is
  adopted for the whole stanza, so the inner tags stay exactly as strict as
  before. The same fix makes a *second* V4.1 stanza work in a renderer that
  outlives the first: `DsmlParser::reset` used to drop back to V4 and go deaf.
  `trace-stream` 0.1.4.

## [5.1.2] - 2026-09-13

### Fixed

- **The tail of a streaming sentence no longer waits for the tool to finish.**
  `OutputLog` re-renders a live markdown segment at most once per 100 ms
  (`MD_RENDER_MIN_GAP`), because highlighting a code block recompiles a
  tree-sitter query and rendering per token is quadratic in the block's length.
  Tokens arriving inside that gap were deferred behind `md_dirty` and committed
  only by the *next* `visible_text` call or by the segment closing — and a
  generation that stops emitting visible text to open a DSML tool stanza does
  neither, so the last tokens before the stanza stayed off screen for the whole
  duration of the tool and the sentence appeared to complete itself when the
  result landed. `OutputLog::md_tick` now commits a due deferred render on the
  draw clock, called once per frame by `busy_ui_loop` for the main log, the
  `/btw` panel and each sub-agent run. The throttle still bounds highlighting
  cost: a frame re-renders only once the gap has elapsed.

## [5.1.0] - 2026-09-13

### Added

- **DeepSeek V4.1 Flash is a model family of its own.** Not a V4 revision:
  different weights, a different tokenizer and a third DSML dialect whose tags
  carry a leading space (`<｜DSML｜ calls>` where V4 writes
  `<｜DSML｜tool_calls>`), so `deepseek41` gets its own `ModelFamily`, its own
  `.ds41.kv` transcripts beside V4's in the same cache directory, and the V4.1
  tools prompt and syntax reminder ported byte-for-byte from the C reference.
  The family is resolved from the GGUF's own `general.architecture`, so nothing
  has to be declared: V4 stays the default artifact set and the only manifest
  plank publishes, and V4.1 is reached by pointing `-m` at a V4.1 GGUF. Metal
  only.
- **V4.1's native reasoning effort is a number, and plank uses it.** The family
  takes an explicit effort of 0..100, so `low`, `medium` and `max` are labels
  for the 25, 75 and 100 the model is actually told, `/think <n>` sets the
  number directly, and the footer shows the number in force rather than the
  label. `off` stays `off`, because thinking-disabled is a distinct state and
  not effort zero. plank's own brief-reasoning prose preamble, which exists
  only because other families have no such knob, is no longer injected on top
  of a line the model understands: 97 tokens of plank text gone on V4.1 `low`,
  the C's own 24-token effort line kept. Every other family is byte-identical.
- **plank yields the model under memory pressure and picks the turn back up.**
  When macOS reports memory pressure at a turn boundary, plank releases the KV
  cache and the engine session rather than being killed or thrashing, announces
  what it did, and restores to the same continuation when pressure clears. A
  hysteresis keeps it from flapping between release and rebuild, a refused
  yield is retried instead of wedging the machine until a full dwell has
  passed, and the yielded state is visible as a `⏸ paused: memory` segment on
  the footer so a wait does not read as a hang. A yielded session's restore
  target is held out of the KV sweep, so the thing it is waiting to come back
  to cannot be collected while it waits.
- **`/toks` charts prefill speed beside generation speed.** Two panels on the
  same rows rather than one, because the question a slow pass raises is
  comparative: prefill-bound or decode-bound. Each keeps its own braille line
  and its own now, average, minimum and maximum.
- **`/hooks on|off` and `/skills on|off`.** Both were list-only; each is now
  also a session master switch. `/hooks off` closes the gate every one of the
  eleven hook kinds funnels through, `/skills off` stops skill expansion on
  both routes it has, the slash command and the `skill` tool. Neither writes
  anything to disk, so a restart returns to the configured behaviour.
- **Unnamed sub-agents get a name.** Every sub-agent without one was labelled
  `sub-agent`, so a log holding several could not tell them apart. Each now
  draws the next NATO phonetic word in lowercase: alpha, bravo, charlie, delta.
  Past zulu it laps with a suffix, so it never runs out and never repeats. A
  named sub-agent draws nothing.
- **Diff cards are syntax-highlighted.** The red and green rows are painted by
  the same tree-sitter highlighter the markdown code fences already used, with
  each side of each hunk highlighted whole so a block comment or a multi-line
  string is coloured consistently across rows. The language comes from the
  path's extension; an unlisted extension falls back to exactly the old flat
  rendering, because a wrong grammar looks worse than none.
- **`!!` output opens in a scrollable panel.** `!!` is shell you ran, not part
  of the conversation, so it now gets the same dismissable panel `/context` and
  `/usage` use, titled with the command that produced it. `!` still prints
  inline.
- **Clicking the footer's brain toggles thinking visibility.** The hit box
  spans the whole `🧠 med` segment and flips `ui.showThinking` for the session
  only, never touching `settings.json`: a glyph you can hit by accident must
  not rewrite a preference. `/config ui.showThinking` still persists.
- **A 💾 marker on the footer while the model streams experts from SSD.**
  Steady whenever streaming is on for the loaded model, blinking while a pass
  is in flight, absent otherwise. It is a proxy for "this model streams", not a
  disk-I/O reading.
- **An interrupted model download resumes where it stopped.** Hugging Face's
  CDN rejects an open-ended range for these artifacts, so every interruption
  used to restart from zero: one real interruption cost 88 GiB. Artifacts are
  now fetched in bounded 256 MiB chunks, and a chunk that fails is retried up
  to four times with doubling backoff rather than killing the whole job.
  Cancellation still answers within about a tenth of a second, and the staged
  manifest still moves last.

### Changed

- **A model too large to be resident turns on SSD streaming by itself.** V4.1
  Flash Q2 is 340.60 GiB and the engine refuses to open it on a 128 GiB Mac, so
  the user had to discover `--ssd-streaming` from an error message. plank now
  measures the model file and enables streaming when it exceeds 80% of
  installed RAM less the engine's context buffers, printing the whole
  calculation. An explicit `--ssd-streaming` skips the decision, the streaming
  tuning flags are never touched, and an unreadable model or an unknown RAM
  figure means no auto-enable rather than a guess.
- **A mismatched DSpark drafter no longer stops the model opening.** plank
  auto-paired `~/.plank/ds4flash.dspark.gguf` with any checkpoint and the C
  refuses to open a model at all when the draft model does not match, so V4.1
  and the V4 0731 chat-v2 checkpoint both failed to load until the user found
  `--mtp-off`. V4.1 never auto-pairs a drafter now (upstream implements none),
  and any other failed open is retried once without a plank-chosen companion,
  reporting the original error if that fails too. A companion named with
  `--mtp-model` is never dropped.

### Removed

- **Qwen3.8-Flash-Next support is gone.** Upstream deleted its Metal kernels,
  so the family, the `--qwen` flag, the `qwen` cargo feature, the Qwen artifact
  set, its tool-call dialect and every engine path that selected its PLE
  sidecar or its speculation mechanism are removed. Existing `.qwn.kv`
  transcripts and KV blobs are left strictly alone rather than migrated or
  deleted: a retired model name matches no live family, so those files are
  never listed, swept, restored, or handed to a DeepSeek engine. They are inert
  and no longer loadable, and they are still on disk if you want them.

### Fixed

- **A guard-stopped pass no longer re-prefills its whole prefix to append
  `</think>`.** When the UI closes a `<think>` the model left open before a
  tool continuation, the recorded ids are meant to be kept and the close
  spliced in ahead of the EOS. The code that recognized that shape read the
  span the truncation had already dropped, so it never matched and the
  reconcile fell back to re-tokenizing from text — rebuilding the KV from that
  span on (a recorded session lost a 56k-token prefix to exactly this). The
  decision now runs before the truncate, and the held span is kept. The logic
  moved to `TokenTranscript::think_close`, which is FFI-free and so covered by
  CI rather than only by an engine build.

- **`/config tools.<key>` said "saved" while writing nothing.** `save_to` wrote
  only `tools.loopGuards`; the other eight fields of the section
  (`repeatAdvisory`, `callTimeoutSec`, `spillMaxBytes`, `spillPreviewBytes`,
  `recall`, `fanout`, `runCode`, `bashNotify`) applied to the live session,
  reported success, and were gone at the next launch. All nine are written now,
  keyed exactly as the `/config` form spells them, with a per-field round trip
  through the same path `/config` uses.
- **The session-only toggles provably stay out of `settings.json`.** Clicking
  the footer's brain and `/loopguard` flip the live settings and reinstall them
  without ever reaching disk, which is the bargain a one-keystroke or one-click
  control has to make. `/mc` still persists, because which way you want
  micro-compaction is a preference rather than a thing you want right now.
- **A run whose speculation never started no longer samples greedily.** The
  temperature is pinned to 0 while `--mtp` is on, because the engine's draft
  gate only opens there, but `--mtp` is the default and the decision was made
  during argument parsing, before the model family was known. Speculation can
  still fall away at model-open time, and such a run paid the cost of a feature
  that was not running. The temperature is now settled once the engine can say
  whether it is speculation-capable. An explicit `--temp`, including
  `--temp 0`, always wins.
- **A Responses stream that fails after its 200 now fails the pass.** A
  `response.failed` or `error` frame set `done` and returned, so the turn loop
  took the success path with a zero-token usage fallback and read the silence
  as the model's answer. The provider's message is kept and surfaced as an
  engine error. `response.incomplete` keeps its usage and text and announces
  the truncation reason instead of being treated as a clean completion.
- **The KV ladder is discarded when the reasoning level changes.** Every rung
  was captured under the old level, and the fingerprint hashes the level, so
  after a change no rung could ever be loaded again. Left in place they were
  worse than absent: the ladder read as covered, no new anchor was captured,
  and the blobs leaked on disk.
- **The footer is measured in display columns, not characters.** Every emoji in
  the status bar counted as one column instead of the two it draws, so on a
  narrow terminal plank could pick a footer that then overflowed. Widths are
  measured with the unicode width tables now, the text-default marks carry the
  variation selector they need to measure as they render, and the status bar's
  fallback truncation is ANSI-aware so it can no longer cut mid-escape and
  bleed a colour into whatever prints next.

## [5.0.7] - 2026-09-11

### Changed

- **The parent transcript says it is waiting while a sub-agent works.** The
  pinned progress line under the main transcript showed the verb, the clock,
  the tokens and the t/s of whatever pass the engine was running — which,
  while a sub-agent holds it, is the sub-agent's, not the main agent's. The
  live readout now goes to the sub-agent's own pane, where the roster can
  reach it, and the main transcript reads `Waiting… (for sub-agent <name> to
  complete)`. A finished run's progress line is cleared instead of freezing on
  its last verb.

- **`/context` is live during a turn, not a turn-start snapshot.** The report
  split into the numbers (which only the agent can count, so the worker
  gathers them wherever the transcript grows — at turn start and every tool
  boundary) and the drawing (which needs no agent, so the UI thread redraws on
  every status tick against the tokens resident right then). Open the panel
  mid-turn, or click the `ctx` gauge, and the grid fills as the model
  generates. The rendering moved to its own module and is tested without an
  engine.

### Fixed

- **The `/context` report could show a negative Messages category.**
  `AGENTS.md` and memory tokens are counted from the context collected at
  session start and subtracted from the transcript total, but a `/clear` drops
  the message carrying them while that count stays — and the scaling and the
  grid both then read the negative as real. Clamped at zero.

- **A guard stop no longer leaves the model drafting in the same place.** The
  pass after any reasoning-rung stop is generated with reasoning closed, so
  the answer and the tool calls are the only things it can write. From
  `repro-loop-1789108509` / `-1789108726`: the draft rung stopped a code
  review's synthesis pass, the model said "let me stop the exhaustive analysis
  and deliver findings", listed fourteen of them inside the think block it was
  still in, and was cut at the same byte gate again — two stops, and the turn
  ended with nothing delivered. The three stop messages now also say the next
  reply has no reasoning step. As a side effect a mid-session `/think off`
  reaches the engine's prompt prefix, which it never did before.
- **A draft stop no longer counts against the loop cap.** It gets its own,
  looser tally: a draft stop is an instruction to deliver, not evidence the
  pass was wasted, and ending a turn because the model obeyed it twice is the
  opposite of what it asks. A cycle either side of a draft stop is still two
  cycles.

## [5.0.6] - 2026-09-11

### Changed

- **"failed to open model" now says why.** The message carried the path and,
  on macOS, a Metal-kernels hint; it now adds what `ds4_engine_open` returned
  (or that it returned success with no engine), the family, backend and
  context size plank asked for, the model file's own state — a dangling
  symlink names its target, a directory, an unreadable file, otherwise the
  size — a size mismatch against the installed manifest, which is what a
  truncated or interrupted install looks like, and the same state for each
  companion actually passed, so a Qwen run missing its PLE sidecar says so.
  Companions plank never passed stay unmentioned rather than being reported
  as missing. The assembly is FFI-free and lives in `gguf`, so it is tested
  without the engine submodule.

### Fixed

- **The no-progress notice claimed running a command would have satisfied
  it.** Only a successful `write` or `edit` resets that budget — reads and
  shell commands deliberately do not, since a turn of failed edits and builds
  is what the rule was written for — so the old wording contradicted both the
  code and the comment above the constant, and the stop read as a malfunction
  because it usually lands right after a tool round. It now says what counts.

### Added

- **`/mc [on|off]` and a wastebasket on the footer.** Micro-compaction's live
  state is now on the status bar as `🗑 🟢` (on) or `🗑 🔴` (off), beside the
  loop-guard segment, and **double-clicking it** flips the setting for the
  session. A single click reports the state and names the gesture instead of
  toggling: micro-compaction rewrites old tool results in place and costs a
  rung restore when it does, so a stray press in the status bar must not
  rewrite the transcript. `/mc` is the typed equivalent, and like
  `/loopguard` both work mid-turn, because every micro-compaction check reads
  the setting afresh.
- **The reasoning guard catches numbered-list cycles.** A cycle whose only
  variation is the list ordinal is not byte-exact, so the existing rungs were
  blind to it; numbered lines are now hashed with the ordinal stripped and a
  repeat of at least three distinct items is reported as a cycle. From a
  26-item, 7 KiB cycle that the byte-window rungs could not see.

- **A draft rung on the reasoning guard.** Past an eighth of the pass's think
  budget in reasoning (~12.8 KiB on the 1M-token window, never below 8 KiB), ten
  numbered deliverable headings (`**Bug 3:**`, `1. **Title**`) or 4 KiB of
  fenced code inside `<think>` stop the pass with "write this as your answer,
  not in reasoning": the reasoning was drafting the answer, not deciding what
  to do. Checked after the cycle rungs and before the think budget, counted
  towards the same trip cap, silenced by `/loopguard off` like the rest. From
  `repro-loop-1789060243`, a thirty-one-item code review written inside
  `<think>` for thirteen minutes and never emitted.
- **"Write findings as you find them" in the working-style prompt.** When
  the answer is a list — a review, an audit, a survey of options — the model
  is told to emit each item after `</think>` as soon as it has it rather than
  accumulate the list in reasoning. A system-prompt change, so the first
  launch rebuilds the prompt cache.
- **Repro dumps carry a `## Passes` table.** One row per generation pass:
  when it ended and how long after the previous one, which agent ran it,
  tokens and rate, the reasoning bytes the guard saw, any latched cycle as
  period × copies, the draft rung's heading and fenced-code counts, and why
  the pass stopped (`tool calls: N`, `answer`, `interrupted by user`,
  `guard: cycle|draft|budget`, `tool error`). The `## Generation` section
  also says whether the loop guards were armed and the think budget in
  effect. `repro-loop-1789060243` left it ambiguous whether its 30 KB
  reasoning pass was stopped by the user or a guard; now the dump says.

## [5.0.5] - 2026-09-10

### Added

- **`/toks`: a live chart of generation speed.** A braille line chart of
  tokens per second as a time series: while the model decodes, the rate is
  sampled once a second into a 256-entry process-wide ring, so the x axis is
  decode time and the chart knows nothing about passes or turns. It opens in
  the same dismissable panel as `/usage` (plain text on the piped REPL) and
  also runs mid-turn, redrawing on every status tick so the line grows while
  the model types. The dots are drawn in the theme green.
- **`/exit` and `/quit` work mid-turn, behind a confirmation.** Typing either
  while the model is working opens a `[y/N]` panel; `y` interrupts the turn
  on both routes a generation polls, unblocks a worker parked on `ask`, and
  leaves as soon as the turn stops without running the queued lines or a
  live goal. Any other key keeps the turn running.

### Changed

- **The per-pass reasoning budget scales with the context window.** The loop
  guard's think budget is now a tenth of the context window in bytes
  (`repeat_think_budget`), never below the old 16 KiB, so on the 1M-token
  window it is ~102 KB. Seven dumps from 2026-09-10 showed the fixed budget
  stopping reasoning that was not looping at all: a multi-file feature drafted
  as code inside `<think>`, restarted from zero after every stop. Details in
  `docs/LOOP-FINDINGS.md`.

## [5.0.4] - 2026-09-10

### Changed

- **The expert-routing glyph moved from the status bar to the window title.**
  The busy title now leads with the two-cell braille routing stand-in
  (`crate::experts`) instead of the sparkling rocket, seeded off the live
  decoded token while the local engine works and off the frame counter
  otherwise. The status bar's think segment holds the static 🧠 again, so the
  footer no longer animates under the reader; the rocket survives only in the
  `🚀 Plank loading...` state.
- **A `/init` you type no longer clears the session.** Only the AGENTS.md
  offer at startup clears afterwards, because that clear is what rebuilds the
  session context around the file the turn just wrote. A `/init` run
  mid-session writes `AGENTS.md` and leaves the conversation intact; the next
  `/clear` picks the new file up like any other.

## [5.0.3] - 2026-09-10

### Added

- **Background bash jobs wake the model (`tools.bashNotify`, default off).**
  A job the model leaves running with a short `refresh_sec` no longer has to
  be polled: when it exits, plank appends a `[BACKGROUND JOB NOTIFICATION]`
  user message carrying the same observation `bash_status` would return and
  starts a turn. Each job is announced once, never if the model saw the exit
  itself, and only at a turn boundary: the next tool round, or the idle loop
  of each front end (the TUI tick, a stdin thread in the plain REPL, a bounded
  poll in headless mode that prints `+DWARFSTAR_JOBS_FINISHED <n>` first).
  The TUI does not wake while you have unsent text or a pane open. Turning
  the setting on appends one sentence to the shell rules, so it takes effect
  in a fresh session. Design and verification notes in
  `docs/BACKGROUND-TASKS.md`.
- **`/jobs` and a `⧗ N jobs` footer segment.** The job table (id, pid,
  elapsed, state, output file) opens in the same dismissable panel as
  `/usage`, refreshes while open, and works mid-turn from a snapshot the
  worker publishes at every tool boundary. Clicking the footer segment
  toggles it; the plain REPL prints the table as text.

### Fixed

- **Every tool round under speculative decoding re-prefilled the whole
  conversation.** When a tool stanza closed inside an accepted MTP block the
  loop rewound the KV to the kept token, mirroring the C agent; on DeepSeek
  that rewind cannot roll the compressor frontiers back and marks the
  checkpoint invalid, so the next pass rebuilt from token zero (an 18k-token
  session paid it on every `bash` call, `cached=0` in the KV log). The
  committed tail is now recorded in the assistant span as unrendered shadow
  tokens, so the token buffer mirrors the live KV and the next prompt extends
  it. The ladder rescue also logs an invalidated checkpoint instead of
  returning silently.

## [5.0.2] - 2026-09-09

### Added

- **The AGENTS.md startup offer can be silenced per folder.** When neither
  `AGENTS.md` nor `CLAUDE.md` exists, the offer now has three choices:
  Generate (the default), Not now, and "Don't ask for this folder", which
  records the project path in `~/.plank/agentsmd-skip` so that folder is never
  asked again. The plain-stdin path takes `[Y/n/d]`.
- **The write preview shows a live line counter.** Past the preview cap (now 5
  lines, up from 3) the collapsed body shows a `… N lines` line that ticks as
  the file streams and settles on the permanent `└ N lines` summary. The
  preview header is `Writing <repo-relative-path>` in a bulleted, indented
  block.

### Changed

- **`/usage` typed during a turn opens its panel** instead of dumping the
  report into the scrollback between the model's streaming output. Esc
  dismisses it, PageUp/PageDown scroll it, and the next submit retires it.
- **The rotating tip sits on its own line while the agent works**, below the
  progress row, instead of in the status tail; at rest it stays in the tail.

### Fixed

- **A `/usage` typed mid-write no longer duplicates the line counter.** The
  echo landed after the live counter and the next tick popped the echo instead,
  leaving a stale count above a fresh one. Out-of-stream pushes now retire the
  counter first.

## [5.0.0] - 2026-09-08

### Added

- **Qwen3.8-Flash-Next runs as a first-class model.** `--qwen` selects it,
  reading `~/.plank/qwen.gguf` and its required PLE sidecar from
  `~/.plank/qwen.mtp.gguf`; both are expected to be symlinks pointing at
  whichever build you keep. Everything that differs for Qwen is decided from
  the model's own `general.architecture`, not from the flag, so `-m
  some-qwen.gguf` behaves identically and `--qwen -m a-deepseek.gguf` gets
  DeepSeek behaviour.
- **Qwen's tool-call dialect is parsed and taught.** Qwen does not speak DSML;
  it writes `<tool_call>` / `<function=…>` / `<parameter=…>` and is handed JSON
  function schemas inside `<tools>`. Both the prompt and the parser are ports
  of the C reference for that dialect, and the dialect is selected from the
  model the engine actually loaded, so tool calls now dispatch instead of
  coming back as "invalid DSML tool call".
- **Qwen has its own download and upgrade manifest**, `qwen.manifest`, with its
  own staging area and installed record. The two model sets share nothing on
  disk, because the invariant that makes a swap safe is per-set: the manifest
  moves last, so its presence proves that set landed. An install already on
  disk at the manifest's sizes is adopted rather than re-downloaded.
- **A `compact` tool.** The model can ask for compaction and carries on from
  the summary. Both the tool description and the prompt tell it not to reach
  for the tool unprompted: only the user knows whether the detail a summary
  drops still matters, and plank still compacts on its own when it has to.
- **The footer names the loaded model**: `(local:ds ⚡100%)` or
  `(local:qwen ⚡100%)`. Two local runs in the same directory were otherwise
  indistinguishable in the one place that answers "what am I talking to".

### Changed

- **BREAKING: `--dspark*` and `--ple` are now `--mtp*`.** One concept — predict
  more than one token per step — with a different mechanism per model family:
  DeepSeek speculates from its DSpark draft checkpoint, Qwen3.8 from the MTP
  block inside its own main GGUF. `--dspark` → `--mtp`, `--dspark-off` →
  `--mtp-off`, `--dspark-strict` → `--mtp-strict`, `--dspark-confidence` →
  `--mtp-confidence`, and both the old `--mtp PATH` and `--ple PATH` are now
  `--mtp-model PATH`, the companion GGUF for whichever family is loaded. The
  split between a bare `--mtp` toggle and `--mtp-model PATH` follows the C's
  own CLI. `/dspark` is `/mtp`. The old spellings are gone rather than
  deprecated, so `--mtp x.gguf` now fails with "unknown option" instead of
  silently misparsing the path.
- **One `~/.plank/kvcache` for every model**, with the family in the transcript
  extension (`.ds4.kv` / `.qwn.kv`). Existing untagged `.kv` transcripts are
  renamed to `.ds4.kv` at first launch, at the top level only. The GC is scoped
  to the live family via each blob's recorded model, so neither model's launch
  evicts the other's checkpoints under the shared byte budget.
- **Session name pools are 25% larger** — 62 adjectives and 94 in each
  celebrity pool, taking the name space from 3,750 to 5,828. On a collision the
  name is now reclaimed when the session holding it is already past the session
  TTL, instead of growing a hex suffix; a live session is never deleted to free
  a name, and neither is one whose age cannot be read.
- **The prompt discourages scripted multi-file edits.** A regex that matches in
  one file matches somewhere unread in another, and the damage is silent and
  spread out; the exception is a uniform replacement of one exact string across
  files already inspected.

### Fixed

- **Over-escaped HTML entities in Qwen tool arguments are decoded.** Qwen is
  taught to spell a literal `</parameter>` as `&lt;/parameter>`, generalizes
  the rule, and escapes every `<` it writes — so a task named `Shared<T>`
  displayed as `Shared&lt;T&gt;`, and `write` put those six characters into the
  source file. `&lt;`, `&gt;` and `&amp;` now decode for this dialect, one
  level per pass, so `&amp;lt;` still keeps a literal entity. DSML is
  untouched.
- **Qwen prefill speed is reported.** The C has two prefill hooks and the
  families disagree on which they use; plank listened only on the one DeepSeek
  uses, so a Qwen prefill drove no rate, no bar and no `/usage` sample.
- **A missing model that is not the DeepSeek default no longer offers the
  DeepSeek download.** `--qwen` with an unlinked `~/.plank/qwen.gguf` proposed
  fetching 87 GB of DeepSeek into the Qwen slot, and so did a mistyped `-m`.
- **The Metal kernel list is checked against the C reference.** A submodule
  bump that ships a new kernel used to produce a build that could not open any
  model at all, because the engine compiles one combined Metal source and
  treats every entry as mandatory. A parity test now fails on drift instead.

### Added

- **`/mtp [on|off]` turns speculative decoding on and off mid-session.**
  Speculation verifies its drafts by argmax, so it only runs at temperature 0;
  the switch pins the temperature there and gives back the one you were
  sampling at when you turn it off. `on` is refused without a loaded support
  model — that is chosen at startup (`--mtp`, `--mtp-model`) and cannot be loaded
  into a running engine, so the alternative is a footer marker promising
  speculation no pass will do. The gate in `ds4engine` is now
  `mtp && temperature <= 0`, which makes "temperature 0 with speculation
  off" a state plank can be in and the C reference cannot.
- **`/temp [0..100]` sets the sampling temperature.** Refused while `/mtp`
  is on rather than silently disabling speculation: any temperature above 0
  turns the draft gate off, so the obliging reading of `/temp 0.6` would be
  "quietly stop doing the thing the footer still claims".
- **`/loopguard [on|off]` (alias `/lg`) arms or silences every loop guard** —
  the repetition guard and its think budget, the repeated-call guard and its
  no-progress budget, and the repeat advisory — behind one
  `tools.loopGuards` setting, on by default. Every rung reads the switch at
  each check rather than capturing it at turn start, so it is the one mutating
  command that also works *mid-turn*: the moment you want the guards out of
  the way is usually while they are firing. A silenced guard keeps feeding, so
  turning it back on mid-pass answers from real history instead of handing a
  looping model a clean slate. The switch is session-only and never written to
  disk.
- **Two new footer segments.** `✨` while speculation is on, carrying its
  per-step figures (retiring `⏩`), or `🌡 0.60` while it is off — one slot,
  two exclusive states. `🔁` while the loop guards are armed; the tripped
  marker moved to `♻ looping`, because "watching" and "caught something"
  should not read as the same news.
- **Debug runs dump a repro on the way out.** Under `--debug` (or after
  `/debug on`) a clean exit writes `repro-quit-<secs>.md` and a panic writes
  `repro-panic-<secs>.md`, the latter from the transcript the last pass
  rendered — a panic hook cannot borrow the agent, so the one thing it can do
  is write bytes somebody else prepared. Neither needs anyone to remember
  `/repro` before the session ends, and an ordinary run pays nothing for
  having the hook installed.

### Fixed

- **A long reasoning cycle can now actually be stopped.** Confirming repeated
  copies by re-searching the window needed `cycles * period` bytes of tail at
  once, so the stop rung only ever saw periods up to a quarter of the window
  while the warn rung reached half of it. A cycle in that gap warned forever
  and never stopped: `repro-1788788326` ran a 2434-byte cycle 17 times across
  41 KB with the footer flagging a loop the whole way. The guard now latches
  the block the warn rung matched and verifies each further copy as it
  arrives, which needs two periods of window instead of four and caps no
  period at all. A copy that mismatches, or scrolls out of the window
  unchecked, drops the latch so the check re-latches onto whatever is cycling
  now. Replayed against that dump, the guard stops at 12925 bytes instead of
  running to 46692.
- **A queued prompt is no longer stranded when a turn errors.** Four exits
  from a TUI turn — the worker's error, a worker-thread panic, the `/btw`-only
  drain, and goal adjudication — returned before the queued input was
  reconciled, leaving a row parked in the pending region while its text was
  dropped with the turn's shared state. The next queued prompt then committed
  that stale row instead of its own, so the screen and the transcript
  disagreed; with a remote controller attached, where the queue is the
  bridge's persistent state, remotely queued lines were lost outright. All
  four exits now go through one `reconcile_and_fail` step that commits the
  rows and pushes their text together, then propagates the error unchanged.
- **Resume replay no longer prints tool-result payloads.** A live turn puts
  only the model's own stream on screen, but replay dumped up to twelve lines
  of every tool result in the dim thinking style, so a resumed window was a
  wall of gray no live turn would have produced — and with `showToolCalls`
  off it was backwards, showing results whose calls were suppressed. Replay
  now follows the same saved setting the banners do, and drops a redundant
  "Tool result:" header the payload already carried.
- **A linked worktree's git metadata is writable under the sandbox.** A
  worktree keeps its git state outside the checkout, so the Seatbelt profile
  denied the writes git itself needs there.

- **`view_image` no longer tells the model to shell out to a CLI that does not
  exist.** When no vision encoder was loaded, the tool returned the C
  reference's own refusal, "view_image requires ds4-agent --vision FILE".
  plank's vision is in-process FFI: there is no `--vision` flag and no
  subprocess, so the model dutifully ran `ds4-agent --vision`, got "unknown
  option", hunted `plank --help` for the flag, and concluded the feature was
  broken. The refusal now says vision is in-process, tells the model not to
  retry by shelling out, and names the path the encoder was expected at. Tool
  error text is not parity surface — only the prompts, the DSML syntax and the
  tool-result framing are.
- **A vision encoder that fails to load is reported at startup.** The engine
  loads it best-effort and stays text-only rather than failing the open, so
  the first symptom used to be a refused `view_image` several turns into a
  session. `Ds4Engine::open` now warns, naming the path.
- **An image observation that misses its section is no longer silent.** The
  embedding is matched to its transcript section by exact text; a miss left
  the section tokenized as plain text while the observation still read "Image
  observation attached", so the model was told it could see an image it never
  received and fell back to OCR. A miss is now logged to `~/.plank/errors.log`
  with the section head and the pending count.

- **A main turn that loops twice in a row is stopped**, the same way a
  sub-agent already was. At temperature 0 the pass after the repeat guard's
  error is the same prompt plus one line, so `repro-loop-1788708943` and
  `-1788709421` were one session looping, stopping, and looping again until
  the user quit. The second stop now ends the turn with a red
  `guard: turn stopped…` line; the guard's error stays in the transcript so
  the next prompt sees why.
- **Test loop dumps no longer land in `~/.plank/repro`.** The looping-pass
  unit tests wrote real `repro-loop-*` files under `$HOME`; the agent now
  carries its repro folder and tests point it at a temp directory. Loop
  findings are collected in `docs/LOOP-FINDINGS.md`.
- **A sub-agent's pass now reports live progress.** The roster row and the
  footer took their live token count from the main pass's status snapshots
  only, so a long local sub-agent pass sat on a frozen `↓ n tokens` and a
  climbing clock for its whole duration (13 minutes in `repro-1788690439`),
  reading as a hang. The quiet pass publishes the same snapshots now.
- **Guard stops are red lines on the main window.** When the repeat guard
  stops a reasoning loop, or the loop guard ends a turn, the main log says so
  in red (`guard: stopped a reasoning loop in sub-agent 'x'`), whichever pass
  it happened in. Before, a sub-agent's stop was visible only as a tool error
  inside its own pane.
- **A sub-agent that loops twice in a row is asked for its report** instead
  of retrying up to 40 rounds. At temperature 0 each retry was the same loop;
  the final-round reminder changes the prompt enough to get an answer, and
  if that pass loops too the sub-agent fails with a clear reason.
- **An interrupted sub-agent keeps its partial text in the sidechain dump**,
  so a `/repro` shows what it was generating when Esc landed. It used to be
  dropped, leaving the dump ending on the previous tool result.

### Changed

- **Queued prompts sit in a pinned region below the status bar.** Type while a
  turn is running and the line used to land in the scrollback behind a prose
  notice, then scroll away while it waited. It now holds still in a region of
  its own directly under the status bar until the turn absorbs it, joined by a
  payload-free event rather than a notice, and it survives a resize.
- **The `ask` panel offers "Chat about this".** Every row used to be one of
  the model's own options, so a question you thought was wrong left only `Esc`
  (which tells the model to use its judgment) or `Ctrl-C`. A built-in row now
  says "none of these, talk to me first": it is a decision rather than a
  selection, never ticks in a multi-select, wins over anything ticked with it,
  and the tool result tells the model to stop and wait. plank's own
  confirmation panels — leaving plan mode, the write and web-fetch grants, the
  yes/no panel — do not offer it, because that is not an answer they can act
  on.
- **A frame no longer re-wraps the whole transcript.** Wrapped row heights are
  cached and invalidated by width and by edit, so scrolling a long session
  stops paying to re-wrap every line it is not showing.
- **Hidden thinking shows its first sentence after a tool round.** With
  `ui.showThinking` off, a pass that follows a tool result prints the first
  sentence of its thinking as an output block of its own ("● The trait is
  missing `idle`; adding it."), so a long tool-calling turn reads as progress
  instead of a column of tool counts. One line per pass, capped at 160 characters;
  nothing changes in the prompt or in what the model generates.
- **Tool summary lines name single calls**: `Read src/main.rs`, `Ran cargo
  test`, `Edited Cargo.toml` instead of `Read 1 file`; stanzas of several
  calls keep the counted form. The lines are indented under the output block.

## [4.2.0] - 2026-09-06

### Fixed

- **A blocked tool call could not end a loop.** Once the loop guard refused
  a call, a deterministic model re-emitted the identical stanza every pass,
  and the turn ran until interrupted (19 minutes in the repro). The guard
  now ends the turn after three stanzas in a row refused in full, writing
  the automatic loop repro first; a sub-agent in the same state reports the
  stop to its parent. The refusal's count also stopped rising at 11 once the
  32-call window was full, so every refusal read identically; refused calls
  now stay out of the window and the count climbs by one per refusal.
- **`/repro` names the session file** (`- session file: …/kvcache/<id>.kv`)
  in its header.

### Changed

- **The debug console mirror is opt-in with `--debug`.** plank no longer
  probes for a `turbo-debug-console` or sends it anything unless started with
  `--debug`. `/debug on` and `/debug off` override the switch for the rest of
  the session; turning it on while a console is up connects and replays the
  passes so far immediately, before the next turn.
- **`/repro` copies the dump's path to the clipboard** (`pbcopy` plus OSC 52,
  so it works over SSH too) and says so on its `[repro written to …]` line.
  The automatic loop dump does not touch the clipboard.

## [4.1.4] - 2026-09-06

### Added

- **A debug console that starts late is backfilled.** Connecting
  `turbo-debug-console` to a session already under way replays the assistant
  passes so far into the session window, and the passes of any running or
  recently finished sub-agent into their own windows, before the live stream
  continues. Until now a late console opened blank and finished sub-agent
  windows never appeared.

## [4.1.3] - 2026-09-05

### Added

- **The status bar says when the model is looping.** The repetition guard
  now reports a cycle after two identical repeats of the reasoning tail,
  two cycles before it stops the pass, and the footer shows `🔁 looping`
  next to the ctx gauge for as long as the guard sees it. Until now the only
  sign of a loop was the pass ending with a tool error.
- **A looping pass is dumped automatically.** When the repetition guard stops
  a pass, the agent writes `repro-loop-<time>.md` (with sub-agent sidecars)
  the way `/repro` would, and prints the `[repro written to …]` line, so the
  stall is on disk before anyone has to notice it. Sub-agent sidechains do
  not write their own dump; they ride along as sidecars of the next main one.
- **A one-line record of what each tool round ran.** With thinking hidden,
  the screen used to show nothing between the model's last sentence and its
  next one while a thinking block plus tool round trip went by. A dim
  `Ran 2 shell commands, read 3 files` line now follows each dispatch.
  Thinking on already shows the calls; `/init` stays silent.
- **`/repro` writes sub-agent sidecars.** A sub-agent sidechain is truncated
  out of the transcript the moment it ends, so the main dump could never show
  what a sub-agent did before it was interrupted. The agent now remembers the
  last 8 finished sidechains (serial and fan-out alike) and `/repro` writes
  each beside the main file as `repro-<time>.sub-<n>.md`, with the sub-agent's
  label, task, outcome (`report`, `no report`, or `failed: <error>`), the
  parent message it forked from, and the sidechain transcript. The
  `[repro written to …]` line names how many sidecars went along.
- **The prefill readout shows time left.** The status bar's
  `↑ done/total tokens · N t/s` segment appends `~<eta> left` once the rate is
  known and tokens remain.

### Changed

- **The system prompt asks the model to narrate between tool rounds.** A new
  reminder line tells the model to write one or two plain sentences after
  `</think>` and before every tool-call stanza saying what the last results
  showed and what it will do next, because hidden thinking makes a long
  round look like a stall. Parity fixtures regenerated.
- **`/init` runs quietly.** Tool banners, the `write` content preview and
  tool results are suppressed during the generation turn regardless of the
  `ui.show*` settings, so the AGENTS.md draft no longer scrolls past on its
  way to disk. The file is still written.

## [4.1.2] - 2026-09-05

### Fixed

- **Reading `~/.plank` no longer asks for write permission.** The sandbox
  prompt "This command names ~/.plank. Allow it to write there?" fired on any
  bash command that mentioned the directory, including
  `cat ~/.plank/settings.json`, because the Seatbelt profile is built before
  the command runs and the trigger was a text match. Commands made only of
  known read-only utilities with no output redirect or command substitution
  now skip the question. Anything unrecognised still prompts, and the profile
  itself is unchanged, so a miss costs one extra question rather than a
  silent grant.

## [4.1.0] - 2026-09-05

### Fixed

- **A turn can no longer spend an hour repeating one thought.** The
  repetition guard that already protected `/insights` now watches the
  reasoning of every generation pass (plain REPL, TUI, and sub-agent
  sidechains). When the `<think>` tail cycles, the pass is stopped and the
  model is told to act on the plan it already has. This was measured, not
  guessed: a two-hour session on a small feature request turned out to be one
  149K-character thinking block, three paragraphs repeated 263 times until the
  token cap.
- **`edit` works on CRLF files.** When the whole file uses `\r\n` and the
  model's `old`/`new` text does not, both are converted before matching, so a
  multi-line `old` matches and the file keeps its line endings. Before, every
  such edit failed and a single-line edit silently converted the anchor line
  to LF.
- **`search` skips build output.** Directories carrying a `CACHEDIR.TAG`
  (Cargo's `target/`), `node_modules`, and VCS metadata are no longer
  searched, so a search over `.` no longer returns the `target/package/` copy
  of every source file ahead of the real matches.

### Added

- **`/memory` edits every memory file at once.** It builds one buffer from
  `~/.plank/MEMORY.md` and `./.plank/MEMORY.md`, each between
  `<!-- plank-memory: begin/end <scope> <path> -->` markers, and opens it in
  the built-in editor. On save the buffer is split back along the markers:
  only files whose text changed are written, a file is created when its
  empty section gained text, notes typed between or after sections join the
  section above them, and deleting a section's markers leaves that file
  untouched. Malformed markup (an unclosed or duplicated section) writes
  nothing. The path on a marker is informational; a hand-edited one cannot
  redirect the write. The plain-stdout path prints the combined view.

### Changed

- **Reasoning defaults to low effort.** `--think-low` is now the default and
  `--think` restores the previous medium level. On the same coding request the
  low setting finished in 16 minutes where medium took 23, with the same
  result and no repeated paragraphs in its reasoning.
- **The system prompt gains a "Working style" section** (plank-owned, after
  the native tool schemas, outside the C-parity base): batch independent
  invokes in one stanza, explore briefly then act, decide rather than
  deliberate, keep reasoning forward-moving, edit straight from search
  context, stay in the requested scope, and review diffs per file. The
  provider prompt carries the same rules in native-tool wording.
- **AGENTS.md is the only agent-instructions file plank reads.** `CLAUDE.md`
  is no longer a silent fallback. Instead, an interactive start in a project
  root that has a `CLAUDE.md` and no `AGENTS.md` creates `AGENTS.md` as a
  symbolic link to it (relative target, so the checkout can move), and a
  project with neither is asked whether to generate one with `/init`, in the
  TUI's option panel or at the plain prompt. Headless runs do none of this
  and never write into the checkout or block on a question.
- **Headless runs save their session.** `--non-interactive` now writes the
  transcript to `~/.plank/kvcache` at exit and names it on stderr, so a slow
  or looping run can be analysed afterwards; `--no-session` opts out.

## [4.0.0] - 2026-09-04

### Changed

- **The prompt's phase cursor is drawn into the frame instead of sent as an
  OSC 12 escape.** OSC 12 recolouring was silently ignored by Warp and other
  terminals, so the idle/busy indicator never appeared on them.
  `render_input` now paints it itself with the `nano-cursor` crate: a
  post-pass block cursor over the text just drawn, coloured green while
  waiting on you and red while the agent is busy, re-inking the glyph
  underneath for contrast and covering both cells of a double-width
  character. The real terminal cursor stays hidden (ratatui emits `Hide`)
  but is still moved to the caret after every draw, so IME candidate windows
  and screen-reader focus track the prompt instead of a stale position. The
  now-pointless `ui.cursor` setting, which only ever gated the OSC 12 path,
  is gone.
- **The logo goes back to the plain-eyed plank.** The round spectacles added
  earlier today are reverted; the banner and the macOS notification icon are
  the bare pixel-eyed board again. The embedded copy is materialized to a temp
  file by size, so an already-cached notification icon replaces itself on the
  next notification rather than staying stale.

### Added

- **`--ctx` accepts a `k`/`m` suffix.** A context window is quoted in those
  units everywhere it is discussed — "a 128k context", "the 1M build" — so
  `-c 128k` and `-c 1m` now work alongside `-c 131072`. The multiplier is
  binary, which is where those round figures come from: the default window is
  1048576 tokens, not 1000000. `--session-ctx-size` takes the same spelling
  (its `0`, meaning "no per-session cap", is unchanged). A value that would
  overflow the window is refused rather than wrapped.
- **Model upgrades are driven by a versioned `ds4.manifest`.** It covers all
  three artifacts (main, vision, DSpark) and is compared by a single version
  number, replacing the Hugging Face tree scan and the per-file `.source`
  stamps. When a newer version appears plank asks before doing anything, and
  only on a yes: the download then runs in a detached process that survives
  quitting plank, is verified by SHA-256 as it streams, and is installed at the
  next launch rather than under a running session. Partial and verified files
  live in `~/.plank/staging/` and resume rather than restart. A status segment
  shows progress, Alt-M cancels, and `/model` reports, cancels or starts one.

## [3.6.3] - 2026-09-04

### Fixed

- **Context is compacted between tool rounds, not only between turns.**
  `should_compact` was consulted once, before a turn started, and never again
  while that turn ran — but a turn appends a tool result on every round, so a
  long read/edit/test loop could cross the soft limit many rounds in and keep
  generating against an over-full window. The C reference checks at the top of
  every continuation round (`agent_worker_compact_if_needed`, "soft limit before
  tool continuation") and the port had kept only the pre-turn call; both the
  plain REPL and the TUI worker loop now check per round. The end-of-turn
  opportunistic microcompact did not cover this: it runs only once the turn is
  already over.

## [3.6.2] - 2026-09-04

### Fixed

- **Images actually reach the model, and no longer crash it.** Four separate
  faults sat on top of each other in the vision path, so a pasted or
  `view_image`d picture would abort the process with
  `malloc: pointer being freed was not allocated` — or, when it survived,
  describe something that was never in the image. The engine takes ownership of
  an embedding buffer (and for DeepSeek frees and replaces it outright), so it
  is now handed a `malloc`'d copy instead of a pointer into a Rust `Vec` that
  was being freed twice; a reused message's image span is preserved across
  turns rather than reconstructed, which cannot work because the engine rewrites
  the span it hands back; the encoder's metadata is read before the free that
  zeroes it, instead of after, so the image no longer arrives with an empty
  layout and gets silently dropped along with the message text around it; and the
  prefill chunk was raised from 256 to 512 tokens, above the engine's 384-token
  image-block cap, since it refuses to split a block across chunks and failed
  the whole prefill for anything past thumbnail size. A failed image append is
  now logged instead of swallowed.

## [3.6.0] - 2026-09-04

### Security

- **`write` and `edit` now respect the sandbox.** The bash sandbox has always
  confined model-initiated shell writes to the working directory, the temp
  roots and any `writablePaths`, but the file tools were never asked the same
  question, so a model could write anywhere on disk by choosing `write` instead
  of `echo >`. Both tools now resolve their target through one choke point and
  refuse anything outside those roots (plus `~/.plank` while that grant is
  active) with `Tool error: write path escapes workspace: <path>`. The Seatbelt
  profile and the check are built from the same list, so the two can no longer
  drift. Reads stay uncontained by design. A project's `./.plank/sandbox.json`
  can now only tighten the policy: its `"enabled": false`, `writablePaths` and
  `excludedCommands` are ignored, so a cloned repository cannot widen the
  sandbox of whoever opens it; relaxing it is the user-level file's job.
- **`plank serve` refuses a token-less bind off loopback.** A server listening
  on a non-loopback address with no `--token` hands the model to anyone who can
  reach the port, so it now refuses to start unless `plank serve --insecure` is
  passed explicitly. This is a server-side flag, distinct from the client's
  `--insecure` that allows plaintext `http://` to a remote host. The server also
  checks the bearer token in constant time before reading any body, answers a
  `Content-Length` above 16 MiB with 413, and abandons a connection that sits
  silent for 30 s mid-request.
- **Plugins can no longer reach into `engine`, `worktree`, `tools` or
  `pluginConfig`.** A plugin's `settings.json` is meant to sit below your own
  settings, but for a key you never set it beat the built-in default, which let
  a fetched plugin swap the model, redirect worktree symlinks or enable tools.
  Those four sections are now dropped from the plugin layer with a warning.
  Plugins in `~/.plank/plugins/dev/` now take precedence over same-named ones
  fetched into `~/.plank/plugins/claude/`, so your own copy wins; project and
  `--plugin-dir` plugins still outrank both. URL installs stage under
  `~/.plank/.claude-staging`, outside every scan root, and skill and template
  names containing `:` are rejected like agent names already were.
- **Wasm plugins are quota-bound.** Linear memory is capped at 64 MiB per
  plugin, and `state_set` refuses, before writing anything, a value over 1 MiB,
  a key over 255 bytes, a 257th key, or a component store past 16 MiB.

### Changed

- **`/resume` lists only this project's sessions.** A transcript now records
  the directory it ran in, and the `/resume` picker, its numbered listing and
  `plank --resume` all filter to the current working directory. Sessions saved
  before the field existed have no recorded directory and stay visible
  everywhere, so nothing already on disk disappears from the picker.

- **Child processes run in their own process group and are killed as a
  tree.** Background bash jobs, immediate `!` commands, MCP servers and hooks
  all spawn with their own group, and stopping or timing out any of them sends
  SIGTERM to the group, waits briefly, then SIGKILLs and reaps. A `sleep 600;
  echo ok` or a `cmd | tee` pipeline can no longer outlive its timeout, and a
  hook's `timeout` now applies to compound commands too. Timed-out jobs are
  swept at the top of every tool dispatch rather than only when the model
  polls them. Because the children are no longer in the terminal's foreground
  group, plank now delivers the interrupt itself: Ctrl-C in the REPL or Esc in
  the TUI kills the running command's group and reports exit status 143, where
  before the REPL reached the child only by accident and the TUI never did.
- **Session names are restricted to what `/sessions` can list.** `/rename`
  accepts ASCII letters, digits and `-`, and rejects names starting with
  `sysprompt`, which is reserved for cache files. `_` and `.` used to pass
  validation, but a session so named was silently unlistable.
- **`/rate` and `/config <key> <value>` behave the same in the TUI as on the
  plain REPL.** `/rate [+|-] [note]` now works in the TUI and appears in the
  completion popup; `/config` with a key and value sets and persists the value
  instead of opening the form, which opens only for a bare `/config`.

### Fixed

- **Transcript saves are durable and corrupt files no longer crash the
  session list.** A save is now written, fsynced and renamed into place, and a
  transcript with a corrupt length field is reported as corrupt instead of
  panicking `/sessions`.
- **Multibyte text no longer panics in `/search`, memory injection,
  git-status clipping or the `recall` tool.** Every byte-window slice snaps to
  a character boundary first.
- **Interrupts reach sub-agents and never escalate by mistake.** Esc now stops
  a running sub-agent or fan-out in the TUI; a consumed interrupt no longer
  lets a later Ctrl-C escalate into a force quit; and a prefill after an
  interrupted generation no longer fails on the engine's stale cancel flag.
- **The KV ladder survives `/rollback`, `/fork`, `/rename` and sub-agent
  sidechains.** Rollback discards the ladder, fork truncates it to the kept
  prefix, sidechains never write the live session's payload or rungs, rename
  and delete remove rung blobs, and the KV GC keeps the live session's rungs
  instead of deleting them out from under it.
- **A large streamed `write` no longer stalls the TUI.** DSML parameter parsing
  is incremental and amortised linear, and the output pane scrolls correctly
  past 65535 rows.
- **`/plugins remove .` no longer deletes every dev plugin.** Uninstall
  requires a bare valid plugin name and verifies the target's parent is a
  plugin root.

## [3.5.5] - 2026-08-31

### Added

- **Quitting plank now signs off in the debug console.** A window whose stream
  simply stopped was indistinguishable from a wedged plank, so every live
  console connection — the session's own window and any sub-agent's — gets a
  closing `_plank disconnected: session ended_` rule before the socket goes.
  It is written as ordinary stream bytes rather than a protocol frame, matching
  the console's existing `-- reconnected --` idiom, because the handshake is the
  console's only control exchange and the window is meant to outlive the socket.
  A force quit says so in the reason, since that is the exit where the in-flight
  turn is lost; it is also the exit where no destructor runs, so the farewell is
  sent explicitly there. Best-effort throughout, to the same standard as the
  mirror itself: a console that already went away just fails the write, and
  quitting is never delayed or made noisy by optional dev tooling.

## [3.5.4] - 2026-08-31

### Changed

- **The status-bar spinner verb now follows the phase of the turn.** The single
  flat list of 200 playful gerunds is five pools, and the footer draws from the
  one that matches what the agent is doing at that instant: reasoning verbs
  (`Pondering`, `Elucubrating`) inside a `<think>` block, producing verbs
  (`Composing`, `Wordsmithing`) while it samples the answer, workshop verbs
  (`Hammering`, `Chiseling`, `Prestidigitizing`) while a tool dispatch is
  actually running, and taking-it-in verbs (`Absorbing`, `Perusing`, `Sifting`)
  while the prompt is still prefilling. The verb index is fixed for the turn and
  only the pool it indexes moves, so the word tracks the phase without churning.
  The tool phase is read from the live dispatch rather than from the last status
  the engine published — a dispatch outlives that status — and strictly, so the
  4s label linger window keeps `🔧 bash` in the bar without holding the verb on
  shop tools after the model has resumed. Roughly one turn in twenty ignores the
  phase entirely and reports `Fishing 🐟`, `Napping 😴` or `Moonwalking 🌙`; the
  roll is made once from the turn's own seed, so such a turn stays fun across
  every phase instead of flipping back mid-stream.

## [3.5.3] - 2026-08-31

### Added

- **A session's KV cache is saved at the end of every turn, and when you
  interrupt one.** It used to be written only by `/save` and on a clean exit, so
  a crash, a `kill`, or a closed terminal left the transcript behind with no KV
  next to it and the next `/resume` re-prefilled the whole conversation — at
  local prefill speeds, minutes of it. The capture costs about four tenths of a
  second on a turn that spends far longer than that in prefill. The interrupt
  save waits until the partial reply is in the transcript, so what lands on disk
  always matches what the engine held; the goal loop's adjudication exchange,
  which returned from four of its exits without ever reaching a save, is
  included now.

- **KV snapshot rungs.** plank keeps up to three KV snapshots per live session,
  each recorded with the transcript depth it covers, so a pass that has to
  rewrite an old message can restore a snapshot from *before* that point and
  prefill only the remainder instead of rebuilding from token zero. A snapshot
  is taken immediately before a large tool result is appended, which is the only
  moment early enough to be useful — the rewrite always lands on the oldest
  large result, and by any turn boundary the transcript has already moved past
  it. Snapshots are trusted by their embedded signature alone, are the first
  thing the cache GC evicts under its byte budget, and are deleted when the
  session ends, is replaced, or is fully compacted. This is a mitigation whose
  accepting path only engages under real context pressure; see below.

- **`context.microcompact`**, default `true`. Set it to `false` (or
  `/config context.microcompact false`) to switch micro-compaction off
  altogether. Context is then reclaimed by full compaction alone, which is
  slower but never rewrites transcript text in place — also the cleanest way to
  measure what micro-compaction costs you.

### Fixed

- **Micro-compaction no longer throws away a valid KV cache to save a few
  kilobytes.** Clearing an old tool result rewrites transcript text in place,
  and the engine cannot rewrite behind the live end of its KV — it re-prefills
  from token zero. The pass was gated on *bytes reclaimed* (4 KB), which cannot
  see that cost: one measured pass reclaimed 12 KB of text and paid 14,047
  tokens of prefill, and because it clears one result at a time it re-trips a
  few turns later and pays again. Over an 18-turn session that was five full
  rebuilds and 72,769 still-valid tokens re-prefilled, with prefill taking 26:38
  of 29:05. The gate now weighs bytes reclaimed against the tokens actually
  re-prefilled, and relaxes as the context window fills so cheap relief still
  pre-empts a full compaction. The same session now does no full rebuilds at
  all, with prefill down to 4:24 of 14:56.

- **Softer colours for the working-tree counts.** The footer's `+`/`-` line
  counts move off bright green and red onto a pale mint (256-colour 158) and
  pale magenta (212), the nearest palette entries to `#c3f8e8` and `#ee88db` —
  indexed like the rest of the bar rather than truecolor, and above 15 so the
  user's theme cannot repaint them.

- **A splash while output spills.** Spilling a large tool result to disk is
  over in milliseconds, so it used to leave no trace in the footer at all. A
  💦 now sits in the status line for three seconds after a spill, in its own
  cell ahead of the running-tool label — the tip slot would have been hidden
  behind that label for exactly as long as the splash needed to be visible.

- **`/insights` is differential.** The scan has always been incremental; the
  six model calls were not, and they are what takes minutes. plank now keeps
  the last report beside it in `usage-data/last-report.json` — its sections,
  its statistics and the mtime of every session it covered — and reuses the
  written sections until ten sessions, or a tenth of the history (whichever is
  smaller), are new or have been written to since. Counted per session rather
  than by subtracting totals, so a session that grew by twenty turns counts as
  changed even though the session count did not move. A section the previous
  run dropped is never reused, so it is written on the next run instead of
  staying missing; `/insights fresh` rewrites everything regardless, and
  `fast` neither reads nor writes the state. When there is a previous report,
  the new one opens with a computed **Since** strip: sessions new or updated,
  prompts, lines, files, commits, and any tool or friction category that was
  not there last time.

### Fixed

- **The engine's DSpark notice no longer lands in the middle of the screen.**
  The C library announces `ds4: DSpark target-hidden capture enabled:
  layers=...` on stderr every time a session is created — at startup, on
  `/clear`, for every aside and sub-agent — and it reports a build and weights
  decision nobody can act on. plank now captures stderr around session
  creation and drops that one line, re-emitting everything else, so the
  near-identical failure message on the same code path still gets through.
  Sent upstream as well, gated behind `DS4_DSPARK_VERBOSE`.

- **`/insights` writes the two sections it had always dropped.** "Try this
  next" and "Features to try" were missing from every report ever generated:
  both reason about what to write and then write it — prompts, an AGENTS.md
  line, a ready-to-run snippet — and the shared per-section token budget ran
  out before the JSON object closed, so the answer was never parseable and the
  section was silently skipped. Those two now get twice the budget, any
  section that comes back unusable is retried once with thinking off (the
  whole budget then goes to the answer), and a section that is dropped after
  both attempts is recorded in `~/.plank/errors.log` — a dropped section
  leaves no trace in the finished report, which is how two of them stayed
  missing for as long as they did.

## [3.5.2] - 2026-08-31

### Added

- **`/insights` suggestions are one click from being used.** Every suggestion
  the report makes now carries a Copy button, and the AGENTS.md instructions
  come as a checklist: untick the ones you disagree with, hit "Copy all
  checked", and paste the rest into plank. Feature snippets and suggested
  prompts copy individually. The handler is inlined like the stylesheet — the
  report is still one self-contained local file with no network references,
  and it falls back to a hidden textarea because `navigator.clipboard` is
  unavailable on `file://`, which is exactly where the report is opened.

- **The status footer counts what you have changed.** Beside the directory and
  branch — on the TUI's location row, which answers "which tree am I in" —
  the footer now carries a working-tree summary: `📄 3 · +128 -41`, files
  touched then lines added in bright green and lines deleted in bright red. It
  is one `HEAD`-to-workdir-with-index diff, untracked files included, so a file
  edited and then staged counts once rather than twice. A clean tree shows
  nothing: a permanent `0 · +0 -0` is three columns of noise. The diff is
  cached for a second, because the footer repaints several times a second and
  walking the tree at that rate would cost more than the rest of the line put
  together.

### Fixed

- **A generation no longer opens with a blank line.** The model separates its
  answer from the thinking it just closed with a newline; on the plain path
  that is invisible, but the TUI committed it as an empty row above every
  answer. A visible segment's leading newlines are now dropped.
- **`/insights` stops a section that falls into a repetition loop.** A model
  that runs out of things to say sometimes repeats one clause until the token
  budget runs out — minutes of visible nonsense per section. The stream is
  watched for a cyclic tail and the pass stopped; that section is dropped and
  the rest of the report is written as normal.

## [3.5.0] - 2026-08-30

### Added

- **`/insights` recommends plank features to adopt.** A new "Features to try"
  section names two or three extension points — a skill, a template, a
  subagent, a hook, an MCP server — grounded in the sessions, tool mix and
  error categories the report already measured, each with a ready-to-run
  snippet rather than a description. The prompt carries a catalogue of the
  extension points and where their files live, because the model has no
  reliable knowledge of plank itself, and the report passes it the live
  skill/template/subagent/hook/MCP rosters as `extensions_in_use` so it
  recommends what is missing instead of what is already installed. A point with
  nothing installed is sent as `none` explicitly: an absent line would read as
  "unknown", which is a different thing.

- **`/install-claude-plugin <url|owner/repo> [plugin-name] [--force]`.** Plank
  already understood the Claude Code plugin layout (`.claude-plugin/plugin.json`,
  `commands/`, `hooks/hooks.json`, `.mcp.json`, `settings.json`); this adds the
  missing way to acquire one. Accepts a GitHub repo URL, an `owner/repo`
  shorthand, a browser-copied `/tree/<ref>/<path>` or `/blob/<ref>/<path>` URL
  (resolving the plugin at that path, walking up a level when it names the
  `.claude-plugin` directory itself), a marketplace repository (asks for a
  name, and lists what it offers, when one isn't given or doesn't match), a
  `.tar.gz` over https, or a local directory — so a plugin can be tried before
  it's published. Installs land in `~/.plank/plugins/claude/<name>/`, a third
  scan root after `~/.plank/plugins/dev/*` and before `<cwd>/.plank/plugins/*`,
  so a plugin you wrote yourself still wins a bare-name collision; `/plugins`
  lists the origin as `claude` and `/plugins remove <name>` uninstalls it. It
  refuses a tree with no `.claude-plugin/plugin.json`, a symlink escaping the
  plugin tree, an unusable name, a name already installed, and a hook event
  plank doesn't implement (Claude Code's `Notification` and `SubagentStop`
  have no plank equivalent) — only that last refusal is waivable, with
  `--force`, and those hooks are installed but will never fire. Two things are
  rewritten at install time because the formats genuinely differ: Claude
  Code's hook commands reference `${CLAUDE_PLUGIN_ROOT}`, but plank's hook
  runner execs `/bin/sh` with no injected environment, so it's rewritten to
  the actual install path in `hooks/hooks.json` and `.mcp.json` (and moving
  the directory afterwards breaks those hooks, which the command warns about
  when it happens); and Claude Code nests hook events under a top-level
  `"hooks"` key, which is unwrapped so plank's flat-event reader actually
  loads them. `.mcp.json` and `settings.json` need no translation — plank's
  existing plugin loaders already merge them, with a plugin's settings
  sitting below the user's own. Verified end to end against `obra/superpowers`
  v6.3.0, installed from a `/tree/main/.claude-plugin` marketplace URL, with
  all 14 of its skills loading on the next start.

## [3.4.0] - 2026-08-29

### Added

- **Configuration provenance (M0).** `plank --dump-config` and
  `/config --resolved` print every effective setting with the layer it came
  from and the layers it shadowed, so "my setting did not take effect" is one
  command rather than a code read.
- **Loop guards (M1).** A repeat advisory tells the model when it has made the
  same call three times (`tools.repeatAdvisory`, on by default; async job polls
  are exempt), and an optional per-call budget (`tools.callTimeoutSec`) reports
  when a tool overran it. Neither blocks or cancels — both inform the model.
- **Feedback sidecar (M2).** `/rate + note` / `/rate -` records a rating in
  `~/.plank/usage-data/feedback/<session>.jsonl`, deliberately outside the
  transcript, context and KV so the model can never read or play to it.
  `/insights` reports satisfaction over time and the worst-rated turns, and
  now reports ratings orphaned by compaction separately instead of counting
  them.
- **The log-everything invariant (M3).** `tests/log_invariant.rs` asserts
  structurally that every span of an assembled request is either a transcript
  entry or the separately-fingerprinted system prompt, so `/repro` and
  `/resume` cannot silently omit injected text.
- **Output spill (M4).** Oversized tool output is written to
  `~/.plank/spill/<session>/<n>.txt` and the model sees a bounded preview plus
  a `continue_offset` locator it can page with `more`. Applied post-dispatch to
  every tool, including MCP results, which previously had no cap at all.
  Defaults are 1 MiB / 4 KiB (`tools.spillMaxBytes`, `tools.spillPreviewBytes`).
- **Microcompact cadence and keep-policy (M5).** Old tool-result bodies are
  cleared at end of turn without a model round-trip, keeping the newest three
  result messages, anything under 256 bytes, and everything belonging to the
  active task. The pass only fires when it would reclaim at least 4 KiB,
  because rewriting the transcript invalidates the KV prefix.
- **Cross-session search (M6).** `/search <query> [--all]` searches prior
  sessions, scoped to the current project by default. The index archives
  conversation that compaction removes, so history stays findable after the
  transcript no longer holds it.
- **Durable goal state (M7).** `/goal --max N <objective>` runs an adjudicated
  loop; the goal is durable session state that survives `/save`, `/resume` and
  `/compact`. Only an *active* goal is injected into subagent preambles.
- **The `recall` tool (M8).** Gives the model the session index: prior sessions
  scoped to this project, plus the current transcript.
- **Subagent fan-out (M9).** One call runs several independent subtasks and
  joins their reports in a deterministic order. Agents declaring
  `isolation: worktree` run in a throwaway worktree. Serial by design — the
  value is the deterministic join and the isolation, not throughput.
- **`run_code` (M10).** A short script of `read`/`glob`/`edit`/`bash`
  operations executed in one turn. Each operation is routed through the normal
  tool dispatch, so the sandbox, the `~/.plank` grant and the `PreToolUse`
  hooks all apply exactly as they would to a bare call.

### Changed

- **`tools.recall`, `tools.fanout` and `tools.runCode` now default to `true`.**
  Their schemas are part of the standing tools prompt, so `fp1` no longer
  matches the C agent's fingerprint out of the box. This is a versioned
  deviation recorded in `docs/SYSTEM-PROMPT-OVERRIDES.md`; the C-*derived*
  prompt text is still asserted byte-for-byte by
  `tools_prompt_matches_c_source`. Set any of the three to `false` to remove
  its schema.

### Fixed

- `/insights` no longer folds ratings whose turn compaction renumbered into the
  satisfaction statistics; they are reported as orphaned and excluded.
- `/search` no longer loses text that compaction removed from a session.
- `/goal clear` drops the goal outright, and a settled or cleared goal is no
  longer injected into subagent preambles as if it were the live objective.
- The spill tests no longer read and write the real `~/.plank/spill`, where
  blobs left by an interrupted run could make later runs fail.

## [3.3.0] - 2026-08-26

### Added

- **Commits plank writes are signed.** The system prompt now asks the model to
  end each commit message it writes with a blank line and the trailer
  `--with help from plank`. Set `git.signCommits` to `false` in
  `settings.json` (or `/config git.signCommits false`) to drop the
  instruction and leave commit messages to your repository's own conventions.

### Changed

- **DSpark speculative decoding is on by default.** `--dspark` is now the
  explicit opt-in (it was the only way to turn it on), and `--dspark-off`
  selects target-only decode. Because speculation only engages at temperature
  0, a bare run now samples argmax; an explicit `--temp` still wins, and
  `--dspark-off` leaves the 0.6 sampling default in force.

## [3.2.0] - 2026-08-25

### Added

- **Per-model phase times in the exit message.** The session summary used to end
  with one peak prefill and one peak generation rate. A peak is one lucky pass
  and says nothing about where the session actually went, so it now reports, for
  each model that ran, how long that model spent prefilling and generating with
  the session average rate beside each, plus how long it spent running tools:

  ```
  avg deepseek-v4-flash  prefill 12.3s (1420.5 tok/s)  ·  generation 45.2s (38.1 tok/s)  ·  tools 8.4s
  ```

  With more than one model the rows are labeled and aligned with the per-engine
  token rows below them. Tool time is charged at the single dispatch chokepoint
  every front-end shares and attributed to whichever engine drove the turn — the
  alt engine during a sidechain, same rule as the token tally. Online providers
  report neither a token count nor a local rate, so a provider-only session's
  exit message is unchanged.

- **The think segment draws the router.** Two braille cells beside the reasoning
  level stand in for the `MoE` expert routing, re-rolled on every decoded token.
  The real selection never leaves the GPU on the Metal path, so the display is
  derived from the token id rather than read from the engine: it is honest about
  sparsity (a few of many), about routing changing per token, and about the same
  token lighting the same experts — and says nothing about *which* experts. Two
  columns wide, exactly like the 🧠 it replaces, so the footer never reflows.

- **The reasoning level is colored by temperature** — red for `max`, white for
  `med`, blue for `low`, grey for `off` — so a three-column segment is legible
  without reading the word.

- **Greedy chain decode on Metal**, via the ds4 engine's new
  `ds4_session_eval_chain_greedy`. At temperature 0 plank decodes a run of
  argmax tokens with the next token id kept on-device, removing the per-token
  host round-trip (GPU sync, 517 KiB logits readback, CPU argmax). Output is
  bit-identical to the previous path, verified by md5 over the reply.

  **Off on M5.** Upstream measured +1.75% on an M3 Ultra, but on an M5 Max it
  is ~1.3% *slower* — it lost all three interleaved pairs — so the chain is
  enabled everywhere except M5, matching where the fork gates its other Metal
  decode work. `PLANK_GREEDY_CHAIN=1` forces it on to re-measure after a kernel
  change; `DS4_DISABLE_GREEDY_CHAIN=1` turns it off everywhere.

  The engine declines the chain for any session holding a `--dspark`/MTP
  support model, so the two are mutually exclusive.

### Changed

- **The live decode rate is measured from the first token out.** It was anchored
  at the start of the `generate` call, so on a long prompt it divided the token
  count by decode time *plus* prefill *plus* time-to-first-token: the footer
  opened far below the real rate and only crept toward it as the pass ran.

- **The `--dspark` footer segment now reads `1.5t/step`, not `1.5x`.** It was
  always mean tokens committed per speculative step, which is not a wall-clock
  speedup: on Metal it reads well above 1.0 on runs that decode *slower* than
  plain decode, because a batched verify costs more per token than plain decode
  does. The accompanying percentage is likewise a lower bound — plank cannot
  see how many tokens the C actually drafted, only the block size it was
  allowed. `FINDINGS.md` has the measurements.

- **Bumped the `refs/ds4` submodule** to `ivanfioravanti/ds4-metal` for the
  chain-decode API and the pre-M5 Metal decode work.


## [3.1.0] - 2026-08-22

### Added

- **`Ctrl+W` wipes every saved session** from the `/resume` picker. Same
  two-press arming as the single-session `Ctrl+X`, but the confirmation names
  the count — `Ctrl+W again to delete ALL 362 saved sessions` — because this one
  is not undoable. Transcripts and their KV payloads go; the shared
  system-prompt and project checkpoints stay, since rebuilding those would cost
  a full prefill on the next launch for nothing.

### Changed

- **`--dspark` defaults the sampling temperature to 0.** Speculative decoding
  only engages at temperature 0, so asking for DSpark and leaving the 0.6
  default in place silently decoded target-only. An explicit `--temp` still
  wins, in either flag order.

## [3.0.4] - 2026-08-11

### Added

- **`/resume` is a picker now.** In the TUI, a bare `/resume` opens a panel over
  every saved session instead of printing ten numbered lines: type to filter on
  name, title, tag or last prompt, arrow through the results, Space to preview a
  session's last turns, `Ctrl+R` to rename, `Ctrl+X` twice to delete, Enter to
  resume. The plain-stdout path keeps the numbered listing, and `/resume <name>`
  still resumes directly from either front end.

- **`/retitle`** re-derives every saved session's title from its transcript. It
  splices the title record in place rather than re-saving, so the `last used`
  stamps the picker sorts on survive the pass.

### Fixed

- **Session titles no longer name the project instead of the conversation.** A
  title was taken from the transcript's first user message, and the first user
  message is usually the session-start context plank injects itself — so every
  session in a repo was titled `Agent instructions: --- # From: …/CLAUDE.md` and
  the new picker was a wall of identical rows. Titles now come from the first
  turn a human actually typed. Existing sessions keep their stored title until
  `/retitle` is run.

## [3.0.3] - 2026-08-11

### Added

- **plank can read your screenshots.** Image pasting is on by default now, and
  paired with the [`ocr-mcp`](https://github.com/aovestdipaperino/ocr-mcp)
  server the model can act on what you paste: it calls `transcribe_image` on the
  cached path and gets the text back. Transcription runs on your own machine
  against a 0.9B OCR model, so no image leaves the laptop and there is no API
  key. Install it with `brew install llama.cpp && cargo install ocr-mcp` and
  register it in `.mcp.json`; the guide covers fetching the weights.

  The feature had been compiled out behind `--features images` because a pasted
  image reached the model as a path nothing could open, which made the whole
  thing a tease. There is now a tool that opens it.

### Changed

- **Pasted images are cached byte-for-byte.** plank used to downsample every PNG
  to 2000px on its long edge, a rule inherited from an image-upload API limit
  that plank does not have: the ds4 engine is text-only and never uploads pixels
  anywhere. The resampling only discarded the pixel density and DPI metadata that
  an OCR tool then needs. Note that `~/.plank/image-cache/` is bounded by file
  count rather than bytes, so it now grows larger for the same number of images.

## [3.0.2] - 2026-08-11

### Added

- **Plugins load.** A plugin is one directory bundling skills, agents,
  templates, hooks, an `.mcp.json` and a `settings.json`, contributed to a
  session as a unit. plank picks them up from `~/.plank/plugins/dev/`, from
  `./.plank/plugins/`, and from a repeatable `--plugin-dir <path>` that lasts
  for the session — and it reads both its own spelling (`.plank-plugin/plugin.json`,
  `templates/`, `hooks.json`) and Claude Code's (`.claude-plugin/plugin.json`,
  `commands/`, `hooks/hooks.json`). A directory with no manifest but with
  recognizable components still loads, named after itself.

- **A plugin contribution is always addressable as `<plugin>:<name>`,** and keeps
  the bare `<name>` only when nothing else claims it, so your own skills, agents
  and templates never lose theirs to a plugin. Two plugins offering the same name
  both keep only the namespaced form. MCP servers are the exception: the
  separator is `-`, because a server name is embedded in `mcp__<server>__<tool>`
  and split at the first `__` — and a plugin server name containing `__` is
  rejected outright.

- **Plugin settings sit below yours.** The order is defaults, then plugin
  settings in load order, then `~/.plank/settings.json`, then
  `./.plank/settings.json`, then the environment and the command line, so a
  plugin can never override a setting you wrote. A plugin that sets a `safety.*`
  key still beats the built-in default, and plank warns by name when one does.
  Hooks are additive and all run, ordered `~/.plank`, then plugins, then the
  project file.

- **`/plugins`** lists what loaded, where each plugin came from, what it
  contributes, and every warning. Nothing about a malformed plugin is fatal: a
  bad manifest or component demotes itself and says so. There is no installer and
  no marketplace yet — you place the directory yourself.

- **`/goal [--max <n>] <objective>`** hands control back to the model turn after
  turn until the objective is settled, instead of you typing "continue". After
  each turn plank asks for a one-line adjudication (`ATTAINED`, `UNATTAINABLE`,
  `NEEDS_USER` or `CONTINUE`) and stops on the first terminal verdict, printing a
  closing line with the reason and the iteration count. Anything unparseable
  reads as `CONTINUE`, so a parse miss costs an iteration rather than falsely
  declaring success, and the cap (20 by default) bounds the loop. Ctrl-C in the
  plain REPL and Esc in the TUI end the goal, not just the turn in flight.

- **The sandbox can grant `~/.plank` writes on request,** per session, for the
  cases where a tool legitimately needs to write into plank's own home.

## [3.0.0] - 2026-08-10

### Added

- **A session is named the moment it starts, and the name is on screen the whole
  time.** The memorable `adjective-celebrity` name used to be minted at save
  time, so until you quit there was nothing to call the conversation you were
  having. It is now minted at session start (and again on `/new`), and the TUI
  floats it at the right end of the rule above the prompt — so the name a
  transcript will be saved under is visible from the first frame.

- **`/rename <name>`** changes the name later saves use. Nothing already on disk
  is touched: a session saved before the rename stays resumable under its old
  name, so the next save is a logical copy rather than a move. Names are
  validated rather than sanitized (letters, digits, `-`, `_`, `.`), so the name
  you see is the name you typed, and a name already on disk asks before taking
  it — the `ask` panel in the TUI, a `[y/N]` prompt on the plain path, declining
  wherever there is nobody to ask. `/save` already wrote the session without
  quitting; it now reports the name rather than eight characters of it.

- **`/kvcache`** shows the KV cache as the tree it actually is. Every persisted
  snapshot now carries a JSON metadata sidecar recording what it is, the
  fingerprint of the snapshot it extends, the model and reasoning level behind
  it, its size, its hit count, when it was last used, and whether it is pinned.
  The pane draws that tree with `↑↓` to move, `←→` to fold, `p` to pin, `d` to
  delete and `g` to sweep; the plain REPL prints the same tree and takes
  `/kvcache pin|unpin|rm|gc` by fingerprint prefix.

  The metadata is strictly advisory. The signature inside a snapshot's own body
  remains the only thing that decides whether its bytes may be restored, so a
  missing or corrupt sidecar costs display quality and never correctness.

- **`/open [path]`** edits an existing file in the built-in editor: `Ctrl-S`
  saves, `Esc` discards. Bare `/open` reopens the last file a tool call
  edited this session. TUI-only, and it never creates a file.

### Changed

- **The `/resume` picker leads with the session name.** Each row is the name and
  age, then the title, then the last prompt, and the help line says to type the
  name (a number from the list still works). The name is what you type to pick a
  session and, now that it exists from session start, what you were looking at
  on the prompt rule the whole time it ran.

- **Replayed history leaves out the session-start context.** Resuming a session
  used to replay the scaffolding plank injects for the model — agent
  instructions, persistent memory, the sub-agent roster, git status, the date —
  which on a short session was most of what you saw. Those blocks are user turns
  as far as the model is concerned but nobody typed them, so they no longer
  count as turns for the history window and are never rendered. A session that
  holds nothing else replays nothing at all.

- **The KV cache expires on age and is capped on size**, instead of keeping
  only the current fingerprints. The old garbage collector kept exactly the
  live system-prompt and project checkpoints and deleted every sibling, so
  switching model or reasoning level and back paid a full system-prompt
  re-prefill each way. Snapshots now expire on time since last use
  (`kvcache.ttlSessionDays`, default 14; `kvcache.ttlTierDays`, default 30),
  and if the survivors still exceed `kvcache.maxBytes` (default 20 GB) the
  least-recently-used are evicted until they fit. Pinned entries, the chain the
  current launch is using, and any snapshot something newer still builds on are
  exempt, and when everything remaining is protected plank stays over budget
  rather than deleting something it should not. Several system prompts now
  coexist for as long as they are all in use.

- **Every KV body is now a `.kv_raw` file**, so `.kv` means "session
  transcript" and nothing else. The two used to share an extension, which
  forced the collector to filter by filename prefix to avoid eating a
  transcript.

- **`/strip`'s description was wrong** in the guide and is now correct: it drops
  a session's KV payload to reclaim disk and leaves the transcript untouched.
  It never trimmed turns.

### Migration

On the first launch after upgrading, plank deletes the old-format KV snapshots
once and reports how much it reclaimed. **Session transcripts are not touched**,
so every saved conversation still loads; each pays one re-prefill the next time
you open it, and the shared system-prompt and project snapshots rebuild on
demand. If your cache had grown large, expect that first launch to hand back
most of it. The 20 GB ceiling then applies to what you rebuild afterwards.

### Fixed

- **A dropped network no longer freezes the turn with no way out.** Losing the
  link mid-generation — Wi-Fi off, sleep, a NAT rebind — used to hang plank
  indefinitely, with Ctrl-C and Esc doing nothing. Two faults compounded. The
  streaming HTTP agent set no timeouts at all (every `ureq` timeout defaults to
  `None`, and it was the one agent in the tree that did not override them), and
  a silent drop produces no RST or FIN: with the request already sent there is
  no unacked data for TCP to retransmit, so no kernel timeout ever fires and
  the socket sits established but black-holed forever. Meanwhile cancellation
  was polled *inside* the SSE callback, which runs per arriving event — so zero
  bytes meant zero interrupt checks, and the one situation that needed
  cancelling was the one where it could not work.

  The response body now reads on its own thread feeding a channel, and the turn
  polls it with a timeout, so the interrupt flag is checked on a **clock rather
  than on data arrival** — Ctrl-C lands within a quarter second even against a
  dead socket. Ninety seconds of silence is reported as a stalled stream
  instead of a hang, which is sound because both providers keepalive their
  streams. Connect and header timeouts cover a drop *before* the stream starts.
  Both remote engines are fixed. As a last resort, a second Ctrl-C on an
  interrupt the worker has not acknowledged within two seconds force-quits,
  with the status bar saying so.

### Changed

- **The status bar task counter reads `✓ Tasks: 2/5`.** The bare `✓ 2/5` did
  not say what it was counting.

- **The window title shows `❓ waiting for you...` while the `ask` tool has the
  turn open**, so a backgrounded window says the turn is waiting on *you*
  rather than on the model. The title it displaced — normally the `🚀` of a
  running turn — comes back however the question ends, including a declined or
  interrupted one.

### Added

- **DSpark speculative decoding, behind `--dspark`.** DeepSeek's auxiliary
  draft checkpoint for V4 Flash reads hidden states from the main model and
  proposes up to five tokens ahead; the target model verifies them and commits
  only the prefix it agrees with, so one verification pass can advance the
  stream by several tokens. Off by default. `--dspark-confidence F` sets the
  pruning threshold, `--dspark-strict` loads the drafter but keeps target-only
  decode, and sampled decoding never uses proposals — verification is argmax,
  so speculation only applies at `--temp 0`.

  The support model does not need `--mtp`: it resolves to
  `~/.plank/ds4flash.dspark.gguf` and is offered for download (~5.6 GB) through
  the same prompt, resume and progress path as the main model. An explicit
  `--mtp` still wins, since that is also how a legacy one-stage MTP drafter is
  supplied.

  Worth knowing before turning it on: the payoff moved a long way during
  development. Through the M5 decode-fusion work it was a consistent *loss* on
  an M5 Max — 0.71× on generation, because verification and replay cost more
  than the target passes they saved. Upstream then pipelined the Metal verifier
  (`42033ee`), and the same measurement flipped to **1.19×**, with wall clock
  agreeing at 0.81×. Both figures are one machine, one quant, one engine
  commit; treat any DSpark number as attached to a specific engine SHA.

- **The exit message reports the session's peak prefill and generation rates**
  per model, alongside the token totals:

  ```
  peak DeepSeek V4 Flash  prefill 167.1 tok/s  ·  generation 16.8 tok/s
  ```

  Session-scoped on purpose — nothing is written to disk. A peak from last week
  was measured on a different engine build, a different context length and a
  cooler machine, so comparing against it silently is worse than not comparing.
  Both rates exclude the first two seconds of their phase, which is where the
  bias lives: the first decode token pays one-time GPU costs, and a short pass
  divides by an elapsed dominated by fixed setup. A KV-cache restore is not
  counted as prefill, however fast it looks.

- **A third screensaver face: two minions.** `ui.screensaverFace` gains
  `minions` alongside `matrix` and `starfield`, and `random` now draws from all
  three: a pair of minions on the shore of a night lake, who walk, blink, elbow
  each other and fall about laughing, reflected in the water underneath.
  `/minions` opens the same screen on demand, gated by `ui.easterEggs` like the
  games; `↑`/`↓` and the wheel set the pace, `r` strips the scene back to the
  two of them, `t` lays them over live model output. Being weather rather than
  a game it is never parked, scores nothing and leaves no line in the
  scrollback.

  **The whole animation is 218 bytes of the binary.** Six poses of ASCII
  paint-by-numbers live in `src/resources/minions.txt` — 1 440 cells, readable
  and diffable — and that file does not ship: `build.rs` packs it with a
  three-op coder (same cell as the pose before, same ink again, something
  already drawn up to 256 cells back, anything else a literal) into `OUT_DIR`,
  a seventh of the size, and a `const` assertion fails the build if that ever
  stops being true. Nothing else about the scene is stored: the walk, the bob,
  the nudge, the laughter, the stars, the ripples and the reflection all come
  out of one seeded generator and a clock.

  It is also as close to transparency as a terminal gets, in three parts: a
  cell too faint to matter is not drawn at all, `█ ▓ ▒ ░` make the coverage
  ramp into an alpha channel that fading walks down, and glyphs that are shapes
  rather than fills fade by colour instead. Over live output that means the
  model's text survives where the minions are thin, rather than being punched
  out by cells too dark to see.

- **Git worktrees.** `EnterWorktree` / `ExitWorktree` move the session into an
  isolated second checkout of the repository — `.plank/worktrees/<name>`, on
  branch `worktree-<name>` — so a large or speculative change never lands in the
  tree you have open. Entering switches every tool's working directory; leaving
  takes `keep` (worktree and branch stay, for review or merge) or `remove`.
  Everything destructive is fail-closed. A `remove` that would take uncommitted
  files or commits reachable from no other ref is refused, and the refusal names
  what would be lost; so is a `remove` whose state git could not be asked about,
  because not knowing is not the same as knowing there is nothing there.
  `--worktree NAME` and `--worktree-pr N` start a whole session in one, and go
  further than the tool does: the worktree becomes the session's project, so the
  hooks, sub-agent definitions, and settings that apply are the ones found there.
  `isolation: worktree` on a sub-agent definition — or `worktree.isolateAgents`
  for all of them — gives each run its own throwaway worktree, which is what
  makes fanning several agents over the same files safe rather than a race; a
  clean one is removed when the run ends, one holding work is kept and its path
  reported back so it can be merged. Throwaway worktrees leaked by a killed
  process are swept at startup, and only ever ones whose names have the exact
  shape plank itself generates, so a worktree you named is never a candidate.
  `WorktreeCreate` / `WorktreeRemove` hooks replace the git backend outright, for
  a VCS that is not git. Tuned by `worktree.sparsePaths` and
  `worktree.symlinkDirectories`, plus a `.worktreeinclude` file naming gitignored
  files (a `.env`, a local build config) to carry into each new worktree — copied
  only when they are both listed there and genuinely ignored.

- **The status bar's brain blinks while the local engine works.** The 🧠 already
  in the think segment pulses for the whole span of a local prefill or
  generation, and sits still otherwise — so which engine is actually running is
  visible rather than inferred. It answers a question nothing on screen could:
  a `provider: local` sub-agent under a remote main agent looks identical to one
  running on the provider, since the engine-origin segment reports the session's
  engine and never changes. The blink dims rather than blanks, so the bar never
  changes width, and it is driven by a guard held across the pass, so an early
  return or a panic cannot leave it pulsing forever.

- **A third cross-engine sub-agent test: remote main, remote sub-agent, one key.**
  `multi-provider-tests/remote-remote/` runs the main agent on one hosted model
  and its sub-agent on another at the *same* endpoint with the *same* credential
  — the definitions differ only in the model name. That is the case the existing
  two directions cannot reach: when wire format, base URL, and key are all
  identical, a bug that collapses the two engines into one (a client cached on
  the base URL, a key lookup that memoises its first hit, a restore that compares
  the wrong field) shows up only as the sub-agent quietly answering as the
  parent's model. It loads no local model, so unlike the other two it starts
  instantly and runs anywhere. `/usage` reporting one row per model is the check
  that does not rely on a model's own account of which model it is.

### Changed

- **The matrix rain is the default screensaver, and which face you get is now a
  setting.** `ui.screensaverFace` takes `matrix` (the default), `starfield`, or
  `random`. The screensaver used to flip a coin between the two every time it
  opened, which is a nice surprise and a poor default — if you like one of them
  you had no way to say so. `random` keeps the old behaviour for anyone who
  wants it. `ui.screensaver` still says *when* (`1m`/`2m`/`5m`/`never`); the two
  are separate because wanting the rain at five minutes should not require
  spelling that as one combined value. Both cycle in `/config`.


- **Named subagents are dispatched as `/subagent:<name>`, not `/subagent <name>`.**
  The name now rides on the command token instead of being the first word of the
  argument. Two things follow from that. A task whose first word happens to match
  a definition — `/subagent reviewer notes are stale`, say — is no longer silently
  reinterpreted as that persona; the whole argument is the task. And because the
  name is explicit, one that does not resolve is an error naming what *is*
  available, rather than a quiet fallback to the general-purpose subagent that
  looks like it worked. The TUI colours the `:<name>` green when it resolves and
  red when it does not, so a typo shows while you type rather than after you press
  Enter; a half-typed `/subagent:` stays unhighlighted, like any other incomplete
  command. Bare `/subagent <task>` is unchanged.

- **The status bar is two rows.** Row one is the working directory and the git
  branch and nothing else — the answer to "which tree am I in" now holds still
  instead of being shoved around by whatever the model is doing. Row two carries
  everything volatile in the order the single row used: engine origin, think
  level, context gauge, progress or state, task counter, power suffix, remote
  marker, and the tail notification slot. The engine origin moved rows with the
  rest; it used to sit beside the path.
- **The sub-agent roster moved out of the system prompt.** It was the `agent`
  tool's `name` enum plus a per-definition description listing, inside the
  fingerprinted prefix — so editing any definition invalidated `sysprompt.kv`
  and cost a full reprefill of a 1M-token prompt. The roster is now part of the
  Tier-2 project context, which `stable_hash` already keys, so an edit rebuilds
  that far smaller cache and leaves the expensive prefix intact. `name` is a
  plain string in both prompt shapes, and both are now independent of what is on
  disk — which is also what keeps the C-parity fixtures valid, since they lock
  exactly the no-roster bytes. Dispatch is unchanged: an unmatched name still
  runs a general-purpose sub-agent with a `note:` line, and the same visibility
  gates (`auto`, `agents.autoRoute`, a present API-key variable) now filter the
  context roster instead of the schema.

### Added

- **Cross-engine sub-agents, including a local one under a remote main agent.** A
  definition in `~/.plank/agents/*.md` can name the engine its sidechain runs on:
  `provider:` plus `model:` (with optional `base-url:`, `ctx:`, `api-key-env:`)
  for a hosted model, or `provider: local` for the local ds4 engine. When the
  main agent is a provider and a definition asks for `local`, plank loads the
  local model alongside the provider one so the sidechain has something to run
  on — at startup, so a missing model or insufficient RAM fails before the
  prompt rather than mid-turn, and only when a definition actually asks, since it
  costs the full ~82 GB residency. Under a local main agent `provider: local` is
  not an override at all and the sidechain runs on the parent engine.

  Note `provider: local` and *omitting* `provider:` are deliberately different:
  omitting it means "whatever the parent is", which under `--provider` is the
  remote model. Only the explicit spelling triggers the extra load.

## [2.8.2] - 2026-08-06

Beta. The remote-control feature became usable from a browser: `/remote-control`
(`/rc`) starts the server from inside a session and prints a one-click link, and
the bundled web client grew into a real front-end. The `--control*` launch flags
are gone — see Removed.

### Added

- **A `low` reasoning level (experimental).** `/think low` and `--think-low` sit
  below `medium`, asking the model in a preamble to keep its deliberation short.
  This is a *prompt* level, not an engine level: the ds4 engine has no state
  below `DS4_THINK_HIGH`, so `low` is `HIGH` at the FFI boundary plus
  `THINK_LOW_PREFIX` prepended ahead of the system prompt — the same mechanism
  `max` uses, pulling the other way. Unlike every other model-facing string in
  plank it has **no C counterpart**, so `tests/c_parity.rs` cannot check it and
  the model was not trained on it; treat its effect as unverified until measured
  against real traces. Switching in or out of it costs one re-prefill (the prompt
  prefix changes, so the token transcript and KV are dropped), which `off` ↔
  `medium` still does not.

- **Engine origin in the status bar.** A new segment after the dir prefix says
  where inference is running: the provider or remote host's domain
  (`api.anthropic.com`, `localhost`) or `(local)` for the on-device DS4 engine,
  so a footer never leaves it ambiguous whether a turn is going over the wire.
- **Context-window discovery for `--provider anthropic`.** Without an explicit
  `-c/--ctx`, plank asks `GET /v1/models/{model}` for the model's
  `max_input_tokens` and sizes the ctx gauge from that instead of the local
  model's 1M default. Best-effort: any failure keeps the configured value, and an
  explicit `-c` is never overridden. The OpenAI path has no such field to read,
  so it is unchanged.
- **`/remote-control` (`/rc`) starts and stops the remote-control server at
  runtime**, from inside a running TUI session. Bare `/rc` toggles; `/rc on` and
  `/rc off` are explicit and case-insensitive. Turning it on always binds an
  ephemeral loopback port (never a fixed one), and a new activation mints a
  fresh token, printing `http://127.0.0.1:PORT/?t=TOKEN` plus an `ssh -L`
  tunnel hint. Opening that link auto-connects the bundled web client and
  claims control immediately, since typing `/rc` is the operator's own
  consent — no token to paste, no button to press. That link is the only way in,
  so the client's URL and token fields are gone: the token is printed nowhere
  else, and a page opened without `?t=` says so instead of offering controls
  that cannot authenticate. `/rc off`
  tells connected clients, shuts the listener down, and the token dies with it,
  so a stale link is refused; a later `/rc` mints a new port and token. The
  token still lands in browser history and any `Referer` header, an accepted
  trade for one-click attach on a loopback-only listener, not a claim that the
  link is secret.
- **The bundled web client became a real front-end.** It wears plank's own dark
  theme and logo, renders the model's markdown as it streams (keeping the
  model's line breaks, which strict markdown would fold), and shows the same
  directory / branch / engine-origin / reasoning-level segments as the TUI
  footer beside a live context gauge. The prompt is a three-row box with Enter
  to send, Shift+Enter for a new line, and ↑/↓ prompt history; `send` is
  enabled only with something to send and `stop` only while a turn is running.
  There is no frame-kind selector: everything goes as a prompt and the agent's
  own slash dispatcher routes it, so `/btw` and friends work from the browser
  without the page knowing what any of them are.
- **End-of-turn notification for attached clients.** The desktop notification
  only reaches whoever is at the machine plank runs on. A finished turn now
  crosses the wire too: a browser notification where permission allows, an
  in-page banner that needs none, a blip, and a tab-title flash; the terminal
  client prints the line with a BEL. Gated by the same `ui.notifyAfterSecs`
  threshold as the local one, so a turn shorter than it stays quiet everywhere.

- **A dropped connection is unmistakable in the web client.** `disconnected
  (1006)` renders bold in the error colour rather than as grey small print, and
  the prompt is disabled with it: nothing typed after the socket closes reaches
  the agent, and there is no reconnect to wait for, since the token died with
  the server. The placeholder says to run `/rc` again for a new link.

### Fixed

- **`/clear` now resets attached remote clients.** It replaced the session and
  cleared the local log, both local-only, so a browser kept showing a session
  that no longer existed — and the bus still held the pre-clear scrollback, so
  a client attaching afterwards was replayed the transcript that had just been
  cleared. A session reset is now an event on the bus: clients clear, and the
  scrollback goes with it. `/switch` and `/resume` send it too.
- **A turn's end reaches remote status.** Status frames came only from engine
  callbacks during a turn, so the last thing a remote client ever saw was
  `generating`: its context gauge froze and anything keyed off "a turn is
  running" stayed stuck on. A turn now publishes an idle snapshot when it ends.

### Removed

- **The `--control`, `--control-token`, `--control-allow`, `--control-origin`,
  and `--control-queue-max` launch flags.** Remote control now starts only from
  `/rc` inside a running session (see above); there is no longer a way to bring
  a session up already listening from the command line. **This is a breaking
  change** for any launcher or script passing these flags — they are no longer
  recognized. Only the *overrides* went with `--control-origin`/
  `--control-queue-max`: the browser `Origin` allow-list keeps its
  default-deny policy (loopback only) but can no longer be extended, and the
  per-client outbound queue keeps its 1 MiB default but can no longer be
  resized. The headless
  (`--non-interactive`) and piped plain-REPL remote-drive paths were also
  deleted: they were unreachable now that starting the server requires typing
  a slash command in the full-screen TUI, so `/rc` is TUI-only and a piped or
  headless plank cannot be remote-driven.

## [2.8.0] - 2026-08-03

Stable release: the 2.7 beta series promoted, plus the compaction and shell-escape
work below. Everything listed under 2.7.1 through 2.7.9 is now on the stable
channel (`brew install aovestdipaperino/tap/plank-agent`), most notably the
tool-call parsing and system-prompt tokenization fixes in 2.7.8 and 2.7.9.

### Added

- **`!` now feeds its result to the model; `!!` keeps it private.** The old `!`
  behavior (run a shell command, show the output, record nothing) moved to `!!`.
  A single `!` runs the command the same way and then records the command and its
  output in the transcript as one caveated user message, so the model has it as
  history on your next prompt without a turn being spent on it. Output is capped
  at 200 lines / 16 KB, and `<`/`&` are escaped so command output cannot forge
  the framing.
- **`/compact [instructions]`** steers a single compaction pass
  (`/compact keep the failing test cases verbatim`). The argument is added to the
  standing eight-section summary contract rather than replacing it, and sits above
  the closing no-tools instruction so it cannot displace it. Automatic compaction
  sends a byte-identical prompt to before.
- **Compaction progress in the status bar.** While a pass runs, the
  throbber/spinner-verb line below the output is replaced by a flashing
  `compacting` plus an `▰▱` bar and percentage, driven by real prefill progress
  for the bulk of the bar and the summary's length for the tail. The window title
  reads `🗑️ compacting...` for the duration and is restored afterwards, including
  on an interrupted or failed pass.
- **The status footer shows the reasoning level**, as a `🧠 med` segment just
  before the ctx gauge. The level changes how every turn is generated, so it
  keeps a permanent slot rather than appearing only when off the default. The
  three names are abbreviated to a fixed three columns (`off`, `med`, `max`) so
  switching level never shifts the rest of the footer sideways; `/think med`
  parses too, since that is the spelling on screen.

### Fixed

- **A resumed session re-prefilled its whole conversation.** The KV payload
  fingerprint covered the model, system prompt, and rendered transcript, but not
  the reasoning level or the trusted-prefix length — both of which change the
  *tokens* a prompt prefills to while leaving every byte of that text identical.
  A payload written before either changed passed the staleness gate and was
  restored over a KV it did not match. Both are now part of the fingerprint.
- **A repeated `tool_calls` wrapper opener became a phantom tool.** A stanza that
  opens the wrapper twice had the second opener read as an element name, so
  `tool_calls` itself was dispatched as a tool. The wrapper openers are now
  skipped, and the three structural element names can never be named as tools.
- **Compaction hooks fired on only one front-end.** `PreCompact` and
  `PostCompact` ran on the plain-REPL path but not the TUI path, so a hook
  configured by a TUI user — the default front-end on a TTY — silently never ran.
  Both orchestrators now dispatch both events through one shared implementation.
- **A compaction that produced no usable summary destroyed the transcript**,
  replacing it with an empty summary plus the verbatim tail. A pass that comes
  back empty (including a reply that is only a discarded `<analysis>` block) is
  now treated as a failure: the conversation is left as it was, `PostCompact`
  does not fire, and the turn is abandoned rather than continuing on a context
  that was never reclaimed.
### Changed

- **Releases are arm64 only.** Intel Macs cannot run the Metal backend and none
  has the unified memory to hold the model, so the x86_64 build could only ever
  ship the engine-less stub. The bottle and binary tarball are no longer
  produced, and the Homebrew formula requires `arm64` up front instead of
  falling back to a source build that would spend twenty minutes producing that
  same stub.

## [2.7.9] - 2026-08-03

Beta channel on the 2.7 series.

### Fixed

- **A tool call is judged when it closes, not when it opens.** Rejecting a
  stanza the moment its opening marker appeared inside `<think>` was too eager:
  a model reasoning about DSML syntax writes an opening marker mid-thought and
  often closes the thinking block before emitting the real call. The recorded
  repro shows exactly that — a correct, post-`</think>` `edit` call thrown away,
  and the model told to stop calling tools inside thinking, which it had not
  done. It rewrote correct markup and looped. An opening marker is now only a
  candidate; the verdict lands at the stop token, against the thinking state at
  that instant. `</think>` is recognized inside an open stanza too, except
  within a parameter value, where it is payload a `write` or `edit` may
  legitimately contain.

- **Mentioning the markup while thinking no longer costs the turn.** Any
  DSML-shaped bytes inside `<think>` used to raise the placement prohibition at
  stream end, even with no stanza and no stop token — so a model recalling its
  own tool-call format got a tool error back for it.

- **The tool name written as its own element is accepted.** The weights emit
  `<｜DSML｜edit>` in place of `<｜DSML｜invoke name="edit">`, closing with
  `</｜DSML｜invoke>` — their own tell that an invoke was meant. plank already
  tolerated the identical rewrite one level down, for parameters; the invoke
  form was rejected five times in one recorded session, with no recovery. Which
  shorthand a bare element is depends only on whether an invoke is open: before
  one it names the tool, inside one a parameter. Both stay narrow — DSML marker
  present, element name a plain identifier, no `name` attribute — and a name
  that is not a real tool fails at dispatch, by name, which the model can act
  on. The renderer learned both forms, so a shorthand call draws its banner
  instead of running invisibly.

- **The system prompt's tool instructions reach the model as the token they were
  trained as.** `｜DSML｜` is an entry in the model's own vocabulary, but a
  `system` message is tokenized as plain text, so every marker in the tools
  prompt arrived as spelled-out BPE pieces — and a spelled-out marker is what
  the model then reproduces letter by letter and occasionally corrupts
  (`<｜DSinvoke name="bash">`, and the `SSML` misspelling). The built-in prompt
  is now tokenized as rendered chat, as the C reference has always done, which
  turns those 16 markers into single tokens. MCP tool schemas and `-sys` text
  are deliberately left as plain content: both are third-party text, and as
  control tokens either could forge a turn boundary.

### Added

- **`/think off|medium|max` selects the reasoning level**, and `--think-max`
  now means what it says. The engine has always had three levels — the third
  adds a reasoning-effort preamble ahead of the system prompt — but plank
  collapsed the top two and never reached it. The preamble is the reference
  engine's own text, byte-for-byte. It wants at least a 384K context, and below
  that the level is refused rather than silently downgraded, so a request that
  cannot take effect says so.

## [2.7.8] - 2026-08-02

Beta channel on the 2.7 series.

### Fixed

- **Tool calls the updated model weights emit are parsed again.** Two syntax
  shapes appeared after the weights were updated, and each one cost the whole
  turn. The stanza opener now arrives as `<｜DSML｜tool_calls｜>` — the same
  optional trailing bar the closing tags have always tolerated, now on the
  opener. No opener form matched it, so the stanza never opened: the call
  streamed out as prose and the model was told only "DSML markup outside a
  valid tool_calls block", with nothing to identify which part of its syntax
  was wrong.

- **A parameter written as its own element is accepted.** The weights emit
  `<｜DSML｜command string="true">` in place of
  `<｜DSML｜parameter name="command" string="true">`, closed with
  `</｜DSML｜invoke>`. The recorded repro shows the model unable to work
  backwards from the resulting error: it blamed the marker spelling twice and
  then emitted a tool call inside `<think>`. The shorthand is now accepted, but
  narrowly — only inside an already-open invoke, only for a tag whose element
  name is a plain identifier, and only when it carries no `name` attribute. A
  canonical parameter keeps its strict terminator, so a `write` payload that
  itself contains `</｜DSML｜invoke>` is still never truncated.

### Changed

- **The model download fetches the official `-0731` Flash build** (~87 GB), the
  non-preview DeepSeek V4 Flash of 2026-07-31. The architecture is unchanged
  from the April preview — the gains are all post-training — so the engine
  loads it exactly as before. The build a model came from is now recorded
  beside it: previously a bumped default was invisible to anyone who already
  had a file, since only the path's existence was ever checked. The stamp is
  advisory, and unknown never means re-download.

- **Breakout is playable while the model downloads.** Hours is a long time to
  watch a bar fill, so a round sits above the gauge. It never delays the
  transfer; Esc puts it away, and `q` or Ctrl-C abort the download from
  anywhere, so a rally can't trap you. The wall now hangs from the very top,
  and the paddle takes a shorter glide per key press — terminals give discrete
  presses rather than key-down/key-up, so the glide is effectively the step
  size, and a tap that slid the paddle past its own length made fine
  positioning impossible.

- **The TUI banner reads as one masthead**, with the version line set to the
  right of the logo's middle row instead of stacked underneath it.

## [2.7.7] - 2026-07-29

Beta channel on the 2.7 series.

### Fixed

- **A `/btw` answer is closed out when the aside finishes, not when the main
  task does.** A one-line aside is done in a single slice — around two seconds —
  while the main task may have hundreds of tokens left. Its panel line was only
  terminated when the whole multiplexed pass returned, so the answer sat
  unfinished on screen for the rest of the turn.

### Changed

- The aside's share of the thread is now 2:1 over the main task rather than 4:1.
  Measured, the weight mostly matters for a long aside: a one-line answer
  finishes inside a single slice at any weight, and what follows is the main task
  running alone because there is nothing left to share with.
- `README.md` and the site show `/btw` multiplexing as a recording, and no longer
  describe the old freeze-and-resume behaviour. `WHATS-NEW.md` is grouped by
  channel — what is in the betas, then the stable releases — instead of one
  section per version.

## [2.7.6] - 2026-07-29

Beta channel on the 2.7 series.

### Added

- **`/btw` answers beside the running task instead of freezing it.** An in-pass
  side question used to pause the main generation for the whole answer. It now
  runs on a fork of the session, interleaved with the main task at token
  granularity, so the main reply keeps advancing while the answer streams into
  the side panel. The aside gets the larger share of the thread (4:1) — it is a
  short question with someone waiting on it, and at an even split the answer
  took twice as long as it would have alone.

  This is time-slicing, not parallelism: one Metal command queue means nothing
  finishes sooner overall. What changes is that the main task no longer stops.

  One aside runs at a time and questions are no longer queued behind one — with
  the answer already on screen, holding the next question back bought nothing.
  Engines that cannot fork (the stub, remote engines) keep the old
  freeze/answer/resume behaviour.

### Fixed

- **The second `/btw` of a turn no longer re-prefills the whole conversation.**
  It rebuilt every token — 14602 of them on a moderate transcript, around a
  minute of dead air that read as a hang. A suspended pass generates twice into
  one assistant message, but the transcript recorded a span per generation
  while the rendered conversation holds one merged section; reconciliation
  diverged there and the prompt stopped extending the live cache. One assistant
  turn is now one span, and the second aside reuses 99.9% of its prefix.
  Diagnosis in `docs/DOUBLE-BTW.md`.
- **A `/btw` answer no longer loses its last line.** The panel was never told to
  close the final line, so the tail of every answer was dropped.

## [2.7.5] - 2026-07-29

Beta channel on the 2.7 series.

### Changed

- **The status bar holds the name of the running tool for as long as it
  runs.** The label used to be a 5s flash tip, so it could expire while the
  tool was still working, and it competed with the rotating tips for the tail
  slot. It is now posted for the life of the dispatch by an RAII guard,
  lingers 4s past the end so a fast tool stays readable, and is replaced
  immediately when the next tool starts. While it is up it owns the tail
  notification slot — tips are suppressed; the task counter and the rest of
  the bar are untouched — and blinks on an 800ms cycle, alternating the
  shimmer sweep with a dimmed pass at the same width so the line doesn't
  jitter.
- **The CRT power-off animation ends on a thinner trace.** Its last two
  phases used half- and full-block glyphs, which read as a solid bar rather
  than a collapsing scanline. The line is now `▁` (a lower one-eighth block,
  which tiles without gaps where a plain `_` would not) and the final
  phosphor point is a bold `.`, via crt-off 0.1.4.

### Fixed

- **CI is green again on the PDF tests.** `liteparse-pdfium-sys` downloads
  PDFium into `~/.cache/pdfium-rs` and bakes that path into the binary, but
  `rust-cache` restores `target/` and not that directory — so on a cache hit
  the build script never re-ran, nothing re-downloaded, and the baked path
  pointed at a directory the runner didn't have. Every `doc::` test died in
  `dlopen`, which is why 2.7.3 and 2.7.4 both shipped with CI red. The cache
  directory is now cached in its own right, keyed on `Cargo.lock` so a
  dependency bump re-downloads, and the build is forced to re-run when that
  cache is evicted while `target/` stays warm (#78).

## [2.7.4] - 2026-07-29

Beta channel on the 2.7 series.

### Added

- **Invented tool markup no longer scrolls past silently.** A bare `<task>`
  block, the shape the model falls back to for tools it was never trained on
  (#51), was invisible to the streaming detectors: the turn ended with no
  tool call and no error, and the model just tried again on the next turn. A
  detector now recognizes a registered tool name, or a generic `<tool_call>` /
  `<function_call>` / `<invoke ` wrapper, opening a line in the answer region,
  and routes it into the existing correction path so the model is handed the
  DSML syntax reminder instead. It stays quiet inside `<think>`, inside
  fenced code blocks, and mid-sentence in prose; a fence opened while
  thinking and closed just after `</think>` is still recognized as a closer
  rather than mistaken for a fresh opener that would disarm the detector for
  the rest of the answer. Matching waits for the end of the line, so a line
  that opens with a tool tag and then continues in prose is left alone; only
  a line that is nothing but the tag counts, and the error quotes the line
  that was actually seen. Because such a line can only appear after
  `</think>`, this error now takes precedence over the in-think prohibition
  when a generation manages both mistakes at once.

### Fixed

- **Two more shapes of tool call that used to die outright now run.** The
  dropped-leading-bar typo on inner tags (`<DSML｜parameter …>`) is now
  accepted, matching the tolerance the stanza opener has always had; the
  previous "unexpected DSML tag" error it produced sent the model chasing
  the wrong cause, in one recorded case concluding the fullwidth bar
  character itself was wrong. A tool call whose name is the prompt's own
  `$TOOL_NAME` placeholder now gets its own error instead of being reported
  as a placement mistake.
- **In-think rejections are usually logged with the stanza that was
  rejected**, rather than an empty payload, which was the single most common
  entry in `~/.plank/tool-call-errors.log`. The record now falls back to the
  held `<`-anchored tail when the parser buffer has already been drained; when
  no such tail was held the payload is still empty, so this narrows the blind
  spot rather than closing it. A hypothesis that the empty-payload bug
  compounded into a further misdiagnosis downstream, a leaked in-think stanza
  tail being reported as bad syntax rather than misplacement, did not survive
  review: the call site that reports bad syntax outside a stanza guards on the
  same in-think state. The pseudo-tool detector added later in this release
  does report from the answer region without that guard, but only for markup
  the model invented there, and its error deliberately outranks the in-think
  one.
- **Test runs stopped writing to the real error log.** `cargo test` was
  appending its fixture failures to the developer's own
  `~/.plank/tool-call-errors.log`, mixing synthetic test data into a file
  meant to reflect real sessions. Test builds now log to nothing instead of
  a shared machine path, and each log record is written in a single call so
  a concurrent writer can't interleave with it mid-record.

## [2.7.3] - 2026-07-28

Beta channel on the 2.7 series.

### Added

- **A sub-agent output pane on Ctrl-O.** Sub-agent model text no longer
  interleaves with the parent transcript: it streams into a second `OutputLog`
  you toggle to with Ctrl-O, titled `[sub-agent: <label>]` with a
  `ctrl+o: back to main` hint drawn over it without changing the output
  geometry. Scroll, End, jump hints, mouse drag-selection and the code-copy hit
  test all follow the visible pane, and the selection is cleared on a switch so
  a highlight is never painted over the other pane's rows. `/subagent` runs
  follow into the pane too, and a nested `agent` call can no longer clear the
  buffer or end the outer run mid-stream. The pane resets on `/clear`, `/new`,
  `/resume` and `/switch`. Headless and remote paths are unaffected: the
  pane-only events have no wire frame and are never broadcast, and the plain
  REPL keeps printing sub-agent output on stdout while the machine protocols
  keep the null sink.
- **The task, agent and plan-mode tools are always on.** The `tools` opt-in
  block in settings is gone along with its three README rows; there is nothing
  left to enable.

- **PDFs are readable.** `read` on a `.pdf` converts the document to Markdown
  and serves it exactly like a text file — bounded chunks, line numbers,
  `continue_offset=`, and `more` continuing where the last chunk stopped. The
  conversion is [liteparse](https://crates.io/crates/liteparse): spatial text
  extraction over PDFium, with bundled Tesseract OCR filling in pages that
  carry no text layer, so a scan reads as well as a born-digital file.
  Converted Markdown is cached by content hash under `~/.plank/doc-cache`, so
  re-reading a document — or paging through a long one — parses nothing.
  Paragraphs are hard-wrapped to 100 columns on the way in, because liteparse
  reflows each one onto a single line and line-based paging over a 5000-column
  line is not paging at all; tables, headings and fenced code pass through
  untouched. Design and rationale in `docs/LITEPARSE.md`.

  `visit_page` routes documents through the same converter, recognised by URL
  extension or by a `%PDF-` magic in the fetched body, instead of returning
  lossy-decoded mojibake.

  Deliberately **not** a new tool: the system prompt's tool table is frozen by
  `tests/c_parity.rs`, and appending to it would churn the Tier 1 KV
  fingerprint. Extending `read` by extension costs one sentence of prompt —
  which turned out to be the sentence that matters, see *Fixed* below.

  Office formats stay a non-goal for now. liteparse accepts DOCX/XLSX/PPTX, but
  it reaches them by shelling out to LibreOffice or ImageMagick to make a PDF
  first; `DOC_EXTENSIONS` is `["pdf"]` until that dependency is detected and
  degraded from explicitly. The whole thing sits behind the default-on
  `docparse` feature (~17 MB of binary, a CMake build of libtesseract);
  `--no-default-features` gets the old behaviour, where a PDF reads as bytes.

### Changed

- **`/insights` says what it is doing and stops when asked.** The window title
  reads `introspecting...` for the duration, restored by a drop guard so no
  error path can leave it describing finished work. Esc and Ctrl-C now take
  effect: the command runs inside the dispatch, so the event loop was parked
  and no key was ever read — the repaint drains pending keys and raises the
  same shared interrupt flag a SIGINT sets. The session scan polls per session
  and the streaming callback stops the current section rather than waiting for
  the next section boundary. Cancelling is reported as cancelled, not as a
  failure. The report is written to `report.html.tmp` and renamed into place,
  and the render checks between sections rather than mid-string, so a stopped
  run leaves the report you already had intact rather than a truncated one.
- **System status lines are the theme green**, not dim pink, and any http(s)
  URL in the message is lifted to white so the target reads apart from the
  prose (`Opening page ...`, `Searching Google for ...`).

### Fixed

- **The screensaver came up the instant a long generation ended.** The idle
  clock was stamped when an event arrived, so the Enter that submitted the
  prompt started the countdown and it had long elapsed by the time the turn
  finished. `tui_loop` now also stamps after the key match, and remote-driven
  and `--prompt` startup turns stamp at their own call sites.
- **The model would not use PDF support unless the prompt said it existed.**
  `docs/LITEPARSE.md` argued the prompt cost was zero because "the model does
  not learn anything new — documents simply stop being unreadable". False in
  the one way that mattered: a model that believes a `.pdf` is unreadable never
  calls `read` on one. It searched for the file, found it, and shelled out to
  `pdftotext` — slower, unpaged, and absent on most machines. One sentence now
  sits with the other reading rules, outside the C-locked base so the parity
  fixtures stay authoritative.
- **A large PDF was rejected before it was ever converted.** The conversion
  path loaded the file through `read_file_bytes`, which enforces the 16 MB
  `FILE_MAX_BYTES` cap — and did so only to compute a cache hash. That cap
  bounds how much text a read may put in context, which is the wrong rule for a
  PDF: its bytes never enter the context, they are input to a converter whose
  Markdown is paged. A 60 MB manual, exactly the case the feature exists for,
  came back as *too large to read*. Hashing now hands the path to `shasum`,
  which streams it.
- **Tesseract's C++ diagnostics landed on the TUI prompt line.** liteparse's
  `quiet` flag gates only the crate's own logging; the bundled Tesseract writes
  `Detected N diacritics` and friends straight to fd 2 through C stdio, and
  because plank parses in-process those bytes went wherever the cursor happened
  to be. A mutex-serialized `StderrSilencer` `dup2`s fd 2 to `/dev/null` around
  the parse and hands it back afterwards. The regression test converts a noisy
  scanned fixture in a subprocess — in-process fd capture races across parallel
  test threads — and asserts nothing but a sentinel reaches stderr.
- **`/insights` no longer reports timing that does not describe your history.**
  A history recorded before per-message timestamps sums to a near-zero hour
  count, and the model was handed it as fact: "your total time spent is very
  limited, which suggests many quick interactions rather than sustained deep
  work", drawn entirely from the artifact. Timing now counts only when at least
  half the counted sessions carry it — the earlier guard asked merely whether
  the total was non-zero, which `0.3h` sailed past. Unrepresentative timing is
  omitted from the model's context, shown as an em dash in the stat tile, and
  dropped from the terminal summary; the `(unrecorded)` project placeholder is
  never sent as if it were a project name.

## [2.7.2] - 2026-07-28

Beta channel on the 2.7 series.

### Added

- **`/insights`**, a personal usage report over every saved session, written to
  `~/.plank/usage-data/report.html` (owner-readable only) with a condensed
  summary in the terminal. Adapted from Claude Code's builtin of the same name,
  keeping its central discipline: every number is computed deterministically
  from the transcripts — tool mix, languages, lines added and removed, files
  touched, commits, failure categories and per-tool failure rates, reply times,
  activity by hour, and sessions that were live at the same moment — and the
  model is asked only for the prose it cannot replace. Unlike the reference,
  plank does not ask the model to judge each session individually: that is one
  call per session, which does not scale on a local engine, so the model sees
  only the finished aggregate and costs a fixed handful of calls. `/insights
  fast` skips the written sections entirely. Per-session statistics are cached
  under `usage-data/session-meta/`, so a rerun is milliseconds rather than
  seconds; a section whose model call fails is dropped without touching the
  statistics.

  The session format grew two optional, backward-compatible records for this:
  a per-message timestamp on `msg`/`node`, and the project directory the
  session ran in. Sessions saved before this release still load, still count,
  and still contribute every statistic that does not need a clock — the report
  says how many of them there are rather than averaging over a smaller set.

- **A built-in prompt editor behind `Ctrl-G`**, replacing the shell-out to
  `$EDITOR`. It is an in-process, single-buffer fork of
  [Microsoft Edit](https://github.com/microsoft/edit) (MIT, vendored as the
  `refs/edit` submodule and used as a library): plank suspends its own TUI and
  hands over the raw terminal, exactly as it did for a child editor, but with
  no temp file and no process spawn. Undo/redo, selection, clipboard, find and
  replace, word wrap and line numbers, all reachable from an F10 menubar.
  `Ctrl-S` returns the edited text to the prompt; `Esc` discards it, asking
  first when the text actually changed. There is no Save: the buffer starts
  from a string and ends as one. `ui.builtinEditor` (default `true`) or a build
  without the `builtin_editor` feature falls back to `$EDITOR`.
- **A starfield screensaver**, `ui.screensaver`: `1m` (default), `2m`, `5m`, or
  `never`. After that much idle time at the prompt the perspective starfield
  takes the screen, and the next key, click or paste puts the UI back — the
  waking event is consumed, so it does not leave a stray character behind.
  Idleness is measured only in the idle input loop, so it never appears
  mid-turn, and focus or resize events do not count as activity: a window
  manager moving focus around would otherwise keep it from ever appearing.
  Unlike the games it is not an easter egg, so `ui.easterEggs` does not gate it.

### Changed

- **Ctrl-C now interrupts compaction** instead of being ignored until the
  summary finished. Both compaction paths passed the engine a constant
  "never interrupt" predicate, so a summary pass over a full context could not
  be stopped. An interrupted pass now discards the partial summary, leaves the
  conversation exactly as it was, reports
  `Compaction interrupted; keeping the previous conversation state.`, and ends
  the turn. Ported from the C's cooperative-interruption work.
- **The web tools say what they are doing while they do it**: `google_search`
  and `visit_page` publish `Searching Google for ...` / `Opening page ...`
  before they block, as `✦`-prefixed system status lines. Previously a web call
  looked like a hang until its result landed. The same line style now carries
  every agent-about-itself notice.
- **A tool call started inside an unclosed `<think>` is recovered forward**
  when in-think tool calls are prohibited (`engine.thinkingToolCalls: false`,
  the default). Rather than waiting for a `</think>` that never comes and
  dropping the stanza at parse time, the engine force-feeds `</think>` and lets
  the model restart the call on the executable side of it — the turn does real
  work instead of being spent on a rejected call. With `thinkingToolCalls: true`
  the stanza is dispatched as-is, so nothing is injected. Ported from the C
  server's `chat_think_tool_recovery`; per its findings the stanza opening
  itself is deliberately *not* re-emitted, since the model then reads the call
  as already made and ends the turn.
- **A tool call made inside `<think></think>` is now reported to the model as a
  placement error**, not a syntax one. It used to be fed back behind
  `invalid DSML tool call:` with the DSML syntax reminder attached — and if the
  model had stopped mid-stanza, as `incomplete DSML tool call` — both of which
  send it rewriting markup that was already correct. It now gets the same
  sentence the tools prompt gave it ("Tool calls are not allowed inside
  <think></think>; finish thinking before emitting DSML") plus a note that the
  call was not run and should be re-emitted after `</think>`. The C reference
  routes this through its malformed-tool path; this is a deliberate divergence
  from it.
- **`/stars` is gone** — the starfield is the screensaver now, not a command.
  The arcade is five games (`/pelota`, `/breakout`, `/invaders`, `/centipede`,
  `/frogger`); the plain REPL's static-sky rendering went with the command.
- **`engine.thinkingToolCalls` now defaults to `false`.** Tool calls the model
  emits inside `<think></think>` are discarded with a `[tool call ignored: ...]`
  notice, which is strict `refs/ds4` parity; turn the setting on (it is in
  `/config`) to have plank dispatch them instead.
- The KV warm-up names the tier it is prefilling ("Updating project context
  cache") rather than always claiming the system prompt is being rebuilt.
- `dsml.rs` accepts `SSML` as an alias for the `DSML` marker name. The model
  occasionally spells the marker back with the far more common pretraining
  string; without the alias the stanza parsed as nothing, printed raw, and
  ended the turn with no tool error to retry from. The prompt still teaches
  `DSML` only, so this stays a recovery path rather than a second syntax.
- **Rust 1.93 is now the minimum.** The vendored `edit` crates require it.
  CI already builds on stable; a local toolchain older than that will refuse to
  build with a clear `rust-version` error.

### Fixed

- **The starfield screensaver came up on grey instead of black.** Its opaque
  background was painted with `Color::Black`, which is ANSI index 0 — a slot
  terminal themes remap freely, and most render as a dark grey. It is now an
  explicit `Rgb(0, 0, 0)`, which no theme can reinterpret. The same paint path
  backs an opaquely opened arcade game, so those get a real black too.

### Internal

- **CI's format check no longer fails on vendored submodule code.** It ran
  `cargo fmt --all`, which follows the `path =` dependencies into `refs/obscura`
  and `refs/edit` and checks upstream's source against plank's `rustfmt.toml`;
  the result was a red build on every push that said nothing about plank. It is
  `cargo fmt --check` now, which stops at the package boundary.

- **Restored the `refs/openclaw` stanza in `.gitmodules`.** It was dropped while
  `refs/edit` was added, but its gitlink stayed in the tree, so every CI and
  release checkout died at `git submodule update --recursive` before building
  anything. Its old entry carried `update = none`, which is why it had been
  skipped harmlessly until then.

- The compaction prompt is locked with a fixture (`tests/plank_prompts.rs`, the
  mirror of `c_parity.rs` for text plank deliberately does *not* share with the
  C reference). It names the `<summary>`/`<analysis>` tags that
  `compact::extract_summary` parses, so an accidental edit to either half would
  have failed silently at runtime rather than in CI.

## [2.7.0] - 2026-07-27

Stable release: the 2.6 beta line promoted. One addition on top of it.

### Added

- **`ui.easterEggs`** (default `true`) decides whether the arcade exists. Off is
  stronger than hidden: the six commands stop being known, so `/pelota` reaches
  the model as an ordinary prompt exactly like any other unrecognized slash
  command — which is what a shared or managed install that wants no games in it
  actually needs, rather than a command that is recognized and then refused. Every
  entry point checks it, not just the completion path, since a flag that only hid
  them would leave them reachable by typing. The startup line names the setting
  when it is off, so a `settings.json` cannot quietly remove them without saying
  so, and `/config` exposes it as a toggle.

## [2.6.3] - 2026-07-27

Beta patch bump on the 2.6 series.

### Changed

- The arcade speaks English. The games shipped in 2.6.2 with Italian
  user-facing text while the rest of the UI is English; every displayed string
  is translated — the banners, the five scoreboards, the key-hint footers, the
  exit hint, and the closing and resume lines left in the scrollback. The
  `nuova` and `suono` argument aliases are dropped rather than translated, since
  `new` and `sound` were already accepted and meant the same thing; `reset`
  stays as the one real synonym for `new`. The English footers are longer, so
  they truncate sooner on a narrow terminal, but the exit hint is still the last
  thing to go.

### Added

- The README's arcade section leads with a screenshot, which carries the claim
  prose struggles with: `/breakout` running over a turn that is still streaming,
  with the model's output legible underneath the veil.

## [2.6.2] - 2026-07-27

Beta patch bump on the 2.6 series.

### Added

- Six games behind slash commands — `/stars`, `/pelota`, `/breakout`,
  `/invaders`, `/centipede`, `/frogger` — meant to be played *while the model is
  generating*, which is the point of them: waiting on a long turn is the one
  moment a coding agent has nothing for you to do. They are the only commands
  besides the read-only reports that run mid-turn, and they open as a layer over
  the live output, which keeps streaming underneath. Each keeps its own slot, so
  closing one and reopening it resumes where it was; `new` deals a fresh game and
  `sound` turns on blips, and the two compose (`/breakout new sound`). Keyboard
  and mouse both steer. While a game is up the first `Ctrl-C` closes it and a
  second interrupts the model, so a turn can always be stopped. None of them
  appear in `/help` or the completion popup — deliberately, though a test keeps
  the command list in sync with the dispatcher so one can never be forwarded to
  the model as a prompt. Two limits are worth stating plainly: "translucency" is
  not alpha (a cell holds one character and one pair of colors, so the layer
  underneath is dimmed rather than composited, and the sparse glyphs land in the
  gaps), and "sound" is the terminal bell and nothing else — chosen because it
  adds zero bytes to the binary, at the cost of having no pitch or length, so
  cues differ only in count. Physics runs on a normalized field mapped to the
  terminal at draw time, and follows the rule `anim.rs` already sets: state
  advances only through an injected delta and randomness comes from a seeded
  xorshift, so a whole rally replays identically from its seed and is testable
  without a terminal. See the README for controls.
- Tool calls the model emits inside `<think>` are now dispatched instead of
  ignored, behind `engine.thinkingToolCalls` (default on). The system prompt
  drops its in-think prohibition when the setting is on, so the prompt and the
  renderer agree about what is allowed, and the stanza's `<think>` block is
  closed before the `<tool_result>` that follows so the transcript stays
  well-formed. Turning the setting off restores C-parity behaviour, where such a
  stanza is reported as ignored and not run.
- The window title now names plank's phase rather than always reading
  `🪵 plank`: loading before a front end is up, `READY.` while idle at the
  prompt, and the prompt itself (trimmed to 20 characters) while a turn runs.
  Stamped at both front ends' ready points and all three turn-completion
  boundaries, so the TUI and the plain REPL agree.
- A globally-configured MCP server that fails to start no longer throws away the
  system-prompt cache. Tier 1 is keyed on the prompt text, and that text carries
  every connected server's tool schemas, so one flaky server used to change the
  prompt and force the most expensive re-prefill there is. plank now remembers
  each global server's last successful tool advertisement under
  `~/.plank/mcp-advert/` and renders it when that server cannot start, keeping
  the prompt byte-identical and the cache warm. Startup names the server it is
  serving from cache and warns that its tools will report it as down, `/mcp`
  shows the same alongside the cached tool count, and calling one of those tools
  reports the server as not running rather than the tool as unknown — the two
  need different recovery. Project-local servers are untouched: they key the cheap Tier 2 and
  never get cached definitions, so a project prompt cannot advertise a dead tool.
  Records are dropped when the server leaves `~/.plank/.mcp.json`, and never
  when that file is merely unreadable.
- A system-prompt cache miss now explains itself. Tier 1 is the priciest prefix
  to rebuild — everything below it re-prefills too — so instead of silently
  re-prefilling, plank reports that the system prompt changed and shows the
  first few differing lines, diffed against the prompt text behind the previous
  checkpoint. A benign cause (a ticking MCP tool count, a new date) is obvious
  at a glance. The comparison text lives in a `sysprompt-last.prompt` sidecar
  that is only ever used to explain a miss, never to validate a cache, and it
  is refreshed only after a rebuild actually completes.

### Changed

- The CRT-off exit animation lets the final phosphor dot fade instead of
  blinking out: crt-off 0.1.2 decays it on an exponential, gamma-encoded curve,
  given a 0.9s window (was 0.2s, short enough that the old linear ramp read as an
  instant cut) so the glow visibly dies away.
- A `DEADBEEF` sentinel in an API key marks a mock or stubbed endpoint rather
  than a real provider, so `top_p` is omitted from the request body. The filter
  sits at the one place that has the key, covering both providers across
  structured and flat prompts.

### Fixed

- A synthetic `</think>` is no longer appended when nothing was actually going to
  follow it. The close exists only to keep the transcript well-formed ahead of a
  `<tool_result>`, but it fired whenever the renderer's `<think>` was left open at
  stream end — including a stanza discarded in parity mode and a stream cut short
  by an interrupt, where a real abort gets no such close in the C reference. The
  gate is now the reason the pass continues, and a real interrupt is
  distinguished from an ordinary continuation identically on all three turn
  paths. Two related bugs surfaced while testing it: an ignored in-think stanza
  was synced into the renderer's call list before the ignore check ran, so it
  would have been dispatched despite the notice, and the interrupt early-return
  ran after the gate.
- `/resume` replay no longer renders a stored in-think tool call as
  `[tool call ignored]` directly above its own stored result — the replay
  renderer never received the `thinkingToolCalls` setting that the live one did.
- On a provider engine, the structured tool registry filtered servers on `alive`
  while the text prompt deliberately did not, so an offline shadow was advertised
  in the prompt but missing from the table: the model's call came back as an
  unknown tool instead of the "server is not running" message. Both paths now
  mirror each other, keeping the prompt byte-identical and fp1 stable.
- An offline shadow server now reports as offline everywhere. Reading a cached
  resource URI gave the generic "not available", and listing a shadow's resources
  validated the name and then reported zero — both now return the same offline
  sentence through one shared path so the framing cannot drift.
- Startup read `~/.plank/.mcp.json` three times, and an unreadable first read
  followed by a readable third silently yielded an empty eligible set, costing
  every global server its record refresh and its shadow. It is read once now.

## [2.6.1] - 2026-07-26

Beta channel opened on the 2.6 series. No functional changes: the tag carries
only the version bump, and the work drafted against this section during the
series shipped in 2.6.2, where it is now documented.

## [2.6.0] - 2026-07-25

Stable release: the 2.5 beta line promoted. Two visible fixes to how a turn's
progress is shown while the engine works, and one to how the spinner looks
while it works.

### Changed

- The prefill progress bar now spans only the tokens the current pass actually
  evaluates. It previously ran from the cached prefix to the end of the prompt,
  so a warm turn reusing 8000 tokens and prefilling 200 opened at 97% and
  crawled, while the tok/s figure beside it already counted just the new
  tokens. Bar and throughput now describe the same work.
- `/new` and `/clear` hide the input prompt and show a throbber while the KV
  cache is restored, instead of letting the prompt sit frozen. Restoring the
  tier checkpoint reads a snapshot in the tens of megabytes and loads it into the
  backend, so it is brief but visible. Hiding the prompt also prevents typing
  into a session whose KV is still loading. The plain REPL, which has no
  persistent prompt, prints one transient line and erases it.
- **The shimmer sweeping across the spinner verb is shaded in the theme's own
  hue** rather than flat white. All three of its columns were painted pure
  white over the military green, which reads as a blown-out glitch and pulls
  the eye harder than the text it decorates. Each column now takes its
  lightness by distance from the center of the window — brightest in the
  middle, easing back into the theme color at the edges — and the window
  widened to match, so adding a shade softens the sweep in one edit.

## [2.5.5] - 2026-07-25

Beta patch bump on the 2.5 series. One internal refactor with one user-visible
payoff: `/new` no longer stalls, because the KV cache now has a single owner of
its on-disk format instead of five.

### Fixed

- **`/new` and `/clear` no longer rebuild the system-prompt KV cache.** A reset
  makes the next prompt a strict *prefix* of the live KV — a fresh session's
  transcript is the head of the one it replaced — and `ds4_session_sync` cannot
  rewrite behind its live end, so it discarded the whole cache and re-prefilled
  the system prompt from scratch. Worse, `ds4_session_common_prefix` reported
  every token as matching, so the progress bar primed as complete and a
  multi-thousand-token prefill ran with no feedback at all, indistinguishable
  from a hang. A reset now restores the tier checkpoint, so the next turn extends
  it. Measured on DeepSeek V4 Flash for `haiku` → `/new` → `haiku`: a
  2509-token rebuild reported as "100% reused" became a 7-token prefill, and the
  flow went from 31.7s to 19.7s. The post-`/new` state is now identical to a cold
  launch's.
- Prefill progress and the `PLANK_KV_DEBUG` trace no longer conflate "how many
  tokens match the live KV" with "how many will actually be reused". The two
  differ precisely when the engine is about to throw the cache away, so a rebuild
  that genuinely cannot be avoided is now reported honestly instead of as fully
  cached.
- Stale system-prompt checkpoints are garbage-collected. Keying `sysprompt-*.kv`
  by content means every upgrade, global MCP change, or model switch minted a new
  multi-hundred-megabyte snapshot and orphaned the previous one forever; only the
  current one is kept now, and the legacy `sysprompt.kv` is removed.
- KV cache temp files are per-process, so two plank instances persisting the same
  session can no longer interleave into a file that passes its own signature and
  version checks with a spliced body.

### Changed

- **One KV cache format, one owner.** The system-prompt checkpoint, per-project
  tier checkpoints, and session payloads were five code paths — three
  separately reimplementing the same `<fingerprint>\n<bytes>` framing, two
  carrying different payload shapes, plus a legacy `plank-replies-v1` fallback.
  They are now a single `KVCache` value type with one on-disk format, with
  `SessionStore` owning every path and the engine no longer touching the
  filesystem at all. The `Engine` trait shrinks to `get_kv` / `set_kv` /
  `warm_reset` / `warm_append` / `warm_sync`, and startup warming is one generic
  walk over the tier chain (the system prompt is now simply tier 0) instead of
  two separate phases.
- The on-disk cache format carries a version byte, so caches written by earlier
  builds are rebuilt once on first launch. They are pure caches; the cost is a
  single re-prefill.
- Remote runs no longer issue `POST /warm` at startup; the system-prompt prefill
  happens inside the first generation instead. No work is duplicated, but the
  first remote reply shows a longer prefill phase.
- The "system prompt changed" notice no longer includes a diff of what changed.
  It depended on a sidecar file that only the removed warm path wrote.

## [2.5.4] - 2026-07-25

Beta patch bump on the 2.5 series, landing the rest of the 2.6.0 work: session
branching, the native KV cache tier loop, and the Pi-parity quality-of-life
commands.

### Added

- **Session branching** (#65): sessions are now a tree rather than a line.
  `/tree` navigates and marks the active branch, `/fork [n]` branches from an
  earlier user prompt, and `/clone` duplicates the active branch. Existing
  linear sessions load unchanged and, while they stay linear, are written
  byte-identically to before.
- **Native KV cache tiers** (#64): `warm_tiers` walks the cache tiers
  most-stable-first, restoring the deepest still-valid checkpoint and
  prefilling only from the first fingerprint mismatch. The project-stable
  context (AGENTS.md/CLAUDE.md plus local MCP tool definitions) is checkpointed
  per project at `kvcache/<project-key>/project-<fp2>.kv` and shared across
  sessions; the volatile git/date context is prefill-only and never cached.
  Superseded per-project checkpoints are garbage-collected.
- **Session export** (#66): `/export [md|html] [path]` renders the transcript to
  Markdown or a self-contained HTML file.
- **Prompt templates** (#67): Markdown files in `~/.plank/templates` and
  `./.plank/templates` become `/name` commands with `{{var}}` interpolation.
  Built-in commands can never be shadowed.
- **External editor** (#68): Ctrl+G opens `$EDITOR` on the current prompt,
  suspending and restoring the TUI around it.
- **Word-wise prompt navigation** (#73): Alt/Ctrl + Left/Right move by word,
  Alt/Ctrl+Backspace and Alt/Ctrl+Delete kill by word, plus emacs-style
  Alt+B/F/D. Word boundaries are UTF-8 safe and treat all whitespace as
  separators.
- A joke local-inference invoice for `/usage` when running without a provider.
  Token counts stay real; only the billing framing is the gag.

### Fixed

- **Prefill progress double-counted the cached prefix** (#74): the engine
  reports the absolute prompt position, but the callback added the cached base
  to it again. Warm prefills therefore overshot the total, tripped the
  progress-bar headroom clause, and displayed cumulative numbers with inflated
  tok/s. The base is now the bar's floor and the subtrahend for throughput.
- **Warm prefill was discarded on the first question** (#64): tier text was
  tokenized verbatim at warm time but trimmed on the transcript round-trip the
  turn rebuilds its tokens from, so the KV common-prefix probe diverged at the
  first tier and re-prefilled the entire context. Tier text is now canonical.
- **`/clear` and `/new` left the old conversation on screen** (#72): the TUI
  output log is cleared and the banner re-rendered so the display matches the
  fresh session.

## [2.5.3] - 2026-07-25

Beta patch bump on the 2.5 series, landing the first wave of the 2.6.0 work.

### Added

- **Update-available detection** (#56): a best-effort, once-per-day check of the
  GitHub Releases API surfaces a non-intrusive hint when a newer plank exists.
  Offline-safe (silent on failure), cached under `~/.plank`, and disableable via
  the `update.check` setting.
- **Word/character-level diff highlighting** (#62): edit diffs now highlight only
  the changed spans within a line, pairing adjacent removed/added lines and
  falling back to full-line highlighting once the change ratio exceeds ~40%.
- **TUI animation subsystem** (#61): a shared 20 Hz clock drives glimmer, pulse,
  flash, a ping-pong Braille throbber, and a stall-fade, with a hard
  reduced-motion fallback (`ui.reducedMotion`, also in `/config`).
- **Startup context warming** (#63): the session-start context is prefilled into
  the KV so the first turn prefills only the question. The TUI input prompt now
  appears only once warming completes, behind an animated "warming cache" screen.
- **`/version`**, on both the REPL and TUI paths.
- **Rejected DSML tool calls are logged** to `~/.plank/tool-call-errors.log`,
  which is the record later releases mine to find the shapes of tool call the
  model actually gets wrong.

### Changed

- **ds4 engine transcript is token-primary** (#58): the token buffer is now the
  source of truth (C-parity append-only transcript), with text derived from
  tokens, replacing the text-primary reply-splice cache.
- **Hierarchical KV cache tier foundation** (#60): the session-start context is
  split into a project-stable tier and a session-volatile tier, with
  tier-fingerprint chaining and project-scoped checkpoint paths. (Native
  restore-loop wiring tracked in #64.)

### Fixed

- **The CRT power-off animation ran over an all-black image.** Ratatui swaps
  its buffers before `draw()` returns, so the effect rasterized the blank
  post-swap buffer instead of the frame that had just been on screen. The TUI
  loop now snapshots each tick's completed frame and hands the last one back
  to the caller, gated on the effect actually being enabled so there is no
  per-tick cost when it is off.

## [2.5.2] - 2026-07-25

### Added

- **`/renotify`** re-shows the last delivered desktop notification. The
  banner is remembered after delivery, which matters on Ventura and later
  where `_showsButtons` no longer makes a banner stick around to be read.
- **A missing API key falls back to `DUMMY`** instead of erroring, so
  key-less OpenAI-compatible endpoints — a local `ollama serve`, for
  instance — work without inventing a credential for them.

### Fixed

- **Prefill no longer re-feeds the whole conversation** (#57): the model-visible
  task list (#35) was injected as a `[user]` block right after the system
  prompt and rebuilt every turn, so any `task` add/update rewrote the tokens at
  the top of the prompt and broke the engine's KV common-prefix reuse — the
  entire conversation re-prefilled on the next turn (accidental O(turns²)). The
  rendered transcript is now strictly append-only, matching the C reference's
  token transcript: the task list rides in the `task` tool's own observations
  and a one-time re-injection after compaction, never mid-transcript.
- **KV reuse now spans every assistant turn, not just the last one**: the engine
  keeps the exact sampled token ids of every reply still in the transcript
  (retokenizing reply *text* does not reproduce the sampled ids — BPE
  segmentation is many-to-one) and splices each back in, so only the genuinely
  new suffix prefills each turn. The token history is persisted with the KV
  payload, so `/resume` and idle reclaim keep full prefix reuse.
- **TUI no longer hangs on fenced code blocks** (#59): streaming a ```code```
  block wedged the UI at 100% CPU because the markdown segment was
  re-highlighted on every token and `ratatui-markdown`'s tree-sitter
  highlighter recompiles its query per call. Markdown re-rendering is now
  throttled to ~10/second while streaming, with a guaranteed flush at each
  segment boundary; live syntax highlighting is preserved.

### Changed

- **Thinking text is now italic** as well as dim grey, in both the Ratatui TUI
  and the plain stdout renderer, so reasoning reads as background muttering
  distinct from the assistant's real output.

## [2.5.1] - 2026-07-24

### Added

- **MCP Streamable HTTP transport**: `.mcp.json` entries with a `"url"` (plus
  optional `"headers"`, e.g. an `Authorization` token) connect over Streamable
  HTTP — each JSON-RPC message is one POST answered with plain JSON or a short
  SSE stream, and a server-assigned `Mcp-Session-Id` is echoed on later
  requests. Stdio `"command"` servers work exactly as before.
- **Native macOS desktop notifications**: a turn that ran past
  `ui.notifyAfterSecs` (default 10) ends with a banner reading
  `'<prompt...>' finished` — the prompt as the bold headline, the tail of the
  answer as the body (`'...' interrupted` / "Task interrupted" for a
  user-aborted turn) — that persists until dismissed; the `ask` tool and
  awaiting-input also notify. Banners wear the host terminal's icon with
  plank's logo as the content image. `ui.notifications` picks when they fire:
  `always` (default), `unfocused` (only while the terminal window isn't
  focused, tracked via TUI focus events), or `never`; `/notify` toggles at
  runtime. Warp gets native OSC 777 agent notifications too.
- **Window title**: the terminal title shows `🪵 plank`, extended with the
  current prompt (`🪵 plank - fix the bug…`) while a turn runs.
- **Interactive `/config` editor** (#52): a TUI form (and
  `/config <section>.<key> <value>` from the prompt) over every settings key;
  changes write `./.plank/settings.json` and apply immediately. New keys since
  2.0.2: `ui.notifications`, `ui.notifyAfterSecs`, `ui.crtOff`, and the
  `tools.task` / `tools.agent` / `tools.planMode` gates.
- **Status-bar tips and tool flash**: rotating 💡 hints at the tail of the
  status bar (auto-hiding after 10 s); dispatched tools show as a transient
  `🔧 <names>` flash for 5 s; clipboard copies confirm with 📋.
- **Mouse copy**: click-to-copy fenced code blocks (`⧉ copy`), and
  content-anchored drag selection that survives scrolling and copies the full
  underlying text (code blocks verbatim, not soft-wrapped rows). The
  jump-to-bottom hint is clickable.
- **CRT power-off exit animation** on clean TUI exit, colors included
  (`ui.crtOff`, default on) (#54).
- **Web tools**: `google_search` is a client-side DuckDuckGo search;
  `visit_page` fetches pages through the embedded obscura headless browser
  (feature `use_obscura`, statically linked — no external binary) instead of
  curl. Web access asks for consent with an "Always allow" option; failures
  dump details to `~/.plank/errors.log`.
- **System-prompt cache-miss diagnostics**: a rebuild at launch explains why
  (cache missing / prompt changed) with a sanitized red/green diff snippet
  below the warm-up progress bar; `PLANK_DEBUG_SYSPROMPT` instruments the
  cache decisions.
- **`per_project_kv` cargo feature** (off by default): keys the system-prompt
  KV checkpoint by project directory (`sysprompt-<hash>.kv`) so per-project
  prompt inputs (AGENTS.md, local MCP config) don't invalidate other projects'
  snapshots.
- The single-instance error now names the PID holding the lock.
- **Sub-agent tool (`agent`)** (#50): the model delegates a bounded task to a
  fresh scoped sub-agent (a sidechain fork of the transcript) and gets back only
  its final report; nesting is bounded (`SUBAGENT_DEPTH_CAP = 1`). An optional
  `name` selects a `~/.plank/agents` / `./.plank/agents` persona. Wired into both
  the plain-REPL and TUI/worker turn loops.
- **Plan mode (`EnterPlanMode` / `ExitPlanMode`)** (#50): a read-only
  propose-then-approve gate. While active, `write`/`edit`/`bash` are refused and
  read-only tools stay; `ExitPlanMode` presents the plan via the `ask` panel for
  approval (auto-approves in non-interactive runs).
- **Git-style diff card** for `edit` and overwriting `write`: an
  `Update`/`Create(path)` header, an added/removed summary, and `@@` hunks with
  red-background removals and green-background additions (Myers diff via the
  `similar` crate). A `write` to a new file instead streams its content as a dim
  preview while it is generated.
- **`ui.showThinking` setting** (default `true`): when `false`, thinking text is
  produced but not displayed.
- **Read-only reports run mid-turn**: `/context`, `/usage`, `/mcp`, and `/help`
  work while the model is generating, answered from a turn-start snapshot.

### Changed

- The status bar shows context as a bare percentage (`ctx N%`), and the animated
  progress (throbber + spinner verb + token stats) renders on a line pinned
  below the output rather than in the footer. The resting prompt is framed by a
  rule above and below it.
- The system-prompt KV cache, when it needs rebuilding at launch, is warmed
  behind a simple progress bar before the full UI is shown.
- The prompt input word-wraps to the next line instead of scrolling
  horizontally.
- Prefill runs in chunks (fixed at 256 tokens) so Ctrl-C interrupts a long
  prefill promptly; the interim `--prefill-chunk` flag was dropped.
- Tools the DS4 model wasn't trained on (`task`, `agent`, plan mode) are gated
  behind settings and off by default.
- The Homebrew formulas were renamed `plank` → `plank-agent` and
  `plank-beta` → `plank-agent-beta`.

### Fixed

- The turn-end notification headline sometimes showed the last tool result
  instead of the user's prompt (tool results are stored as user-role
  transcript messages and were not filtered out).
- KV caches (`sysprompt.kv`, session payloads) survive plank version changes;
  co-installed stable/beta versions no longer churn the checkpoint on every
  switch — the fingerprint and payload format-version already validate them.
- Sessions with no real activity no longer leave a resume point.
- The TUI no longer freezes on the web-access approval prompt.
- **Provider engine no longer aborts on an HTTP error.** A 4xx/5xx from an
  OpenAI/Anthropic-compatible provider used to propagate out as a fatal
  `EngineError` (crashing the plain-REPL / non-interactive / `-p` paths).
  Transient failures (HTTP 408/429/5xx and connection-setup drops) now retry
  with bounded, jittered exponential backoff (up to 5 attempts, ~250ms→4s,
  honoring `Retry-After`); auth/permission errors (401/403) fail fast with the
  provider's own error message instead of a bare `http status: N`.
- **Smoother remote token streaming.** The provider request now asks for
  `Accept-Encoding: identity`; the default gzip stream was decompressed through
  `flate2`'s fixed 32 KiB buffer and arrived in chunky clumps. Identity encoding
  streams one SSE frame at a time.
- Long scrollback (e.g. the `/context` report) now scrolls all the way to the
  bottom (exact wrapped-line count instead of a char-packing estimate).
- Resumed sessions (`/resume`, `/switch`, `plank /resume`) replay through the
  live renderer, so history returns as markdown with dimmed thinking and
  tool-call banners instead of flat text.

## [2.0.2] - 2026-07-21

Promotes the v2 beta line to stable. Everything accumulated on the beta channel
since v1.6.0 — remote control, remote and hosted engines, the shared engine,
mid-generation `/btw` suspend, checkpoints, per-session KV payloads — ships in
this release, alongside a batch of TUI polish.

### Added

- **Status bar shows the working directory and git branch**: the footer leads
  with the cwd (home collapsed to `~`) and, inside a repository, the current
  branch after a powerline glyph. Both are themed green; the branch is
  discovered with the `git2` crate. Detached HEAD shows a short commit hash.
- **Remote-control interface** (#25): drive a running instance from another
  process or machine over a loopback WebSocket. Mirror output and send
  `prompt`/`command`/`btw`/`interrupt` frames, with single-controller /
  many-mirror handoff and a reconnect grace window. Ships a `plank remote <url>`
  terminal client and a self-contained web client served at `/`. Token auth,
  `--control[=ADDR]`, an `--control-origin` allow-list, and
  `--control-queue-max` slow-client eviction. Also wired the server into the
  live turn loop and added plain-REPL remote drive.
- **Remote and third-party engines** (#26): `plank serve` hosts the local ds4
  engine over HTTP+SSE and `--remote <url>` selects the remote client (sync,
  no async runtime). Third-party providers behind the `Engine` trait:
  `--provider openai` (OpenAI-compatible gateways) and `--provider anthropic`,
  with native tool calls synthesized back into DSML so tools behave identically.
  Anthropic prompt caching via `cache_control` (`--provider-cache`, default on)
  and cross-turn tool-call-id threading.
- **Shared reference-counted engine** (#28): `--shared-engine` serves many
  sessions from one model over a single cooperative GPU thread (round-robin,
  non-preemptible prefill). `--max-sessions` and `--kv-budget-bytes` admission,
  per-session `--session-ctx-size`, idle KV reclamation (`--idle-reclaim-secs`),
  and live `/info` accounting.
- **Mid-generation `/btw` suspend** (#27): an in-pass `/btw` freezes the running
  generation, answers the aside, and resumes with zero re-prefill. On by
  default; `--disable-btw-suspend` restores boundary queueing.
- **`/checkpoint` and `/rollback`** (#29): name a snapshot of the conversation
  (transcript + engine KV) and roll back to it in-session with no re-prefill; a
  rollback is itself undoable via an automatic `pre-rollback` snapshot.
- **Per-session engine KV payloads and `/strip`** (#12): `/save` snapshots the
  engine KV to a fingerprinted `<sha>.payload` sidecar so `/switch` and
  `/resume` skip re-prefilling the whole conversation; `/strip <sha>` reclaims
  the disk. Stale payloads are ignored and rebuilt by a normal prefill.
- **Live command highlighting** in the TUI prompt: a valid `/command` token is
  shown green and the `!` shell-escape marker red as the user types.

### Changed

- **In-pass `/btw` now freezes and resumes by default** rather than
  preempt-and-rerun (see `--disable-btw-suspend` above).
- The session on-disk format carries an optional KV payload sidecar; older
  payload-less sessions still load and list.
- **Prefill footer** now animates with the same spinner verb and throbber as
  token decoding, replacing the static label and progress bar.

### Fixed

- **Scrollback reaches the bottom of long output** (e.g. the `/context`
  report): the view now clamps to ratatui's exact wrapped-line count instead of
  a char-packing estimate that undercounted word-wrapped rows.
- **Resumed sessions render as markdown**: `/resume`, `/switch`, and
  `plank /resume` startup now replay assistant text through the live rendering
  pipeline, so markdown, dimmed thinking, and tool-call banners come back
  instead of flat plain text.

## [2.0.0] - 2026-07-19

Opens the v2 beta channel and promotes v1.6.0 to stable. No functional changes.

## [1.6.0] - 2026-07-19

### Added

- **Live `/btw` side panel**: the main task resumes the instant a side answer
  finishes (it keeps rendering on the left while the finished answer stays on
  the right). The panel persists across turns and closes only with Esc, and an
  idle `/btw` uses the same panel.
- **Memorable session names**: session ids are now `adjective-celebrity` names
  (e.g. `deadly-einstein`) minted on first save, drawn from 50 adjectives and
  150 celebrities (75 scientists / 75 historical-pop-sport, ~50% science), with
  a short guid on filename collision. Legacy 40-hex sessions still load and
  list.
- **Resume from the command line**: `plank /resume [name]` resumes a session at
  startup (a name, prefix, list number, or bare for the most recent), showing
  the recovered history.
- **End-of-session dump**: on exit the transcript is saved and plank prints
  where it landed and how to resume it.
- **`/repro`**: writes a diagnostic dump (the exact rendered engine input plus
  the generation knobs) to `~/.plank/repro/` for bug reports.
- A green rule now separates the scrollback from the resting prompt.

### Fixed

- The "cannot load model" crash when a second instance starts: plank probes the
  engine's single-instance lock file first and exits cleanly with a clear
  message instead of the engine's `exit(2)`.

### Changed

- `cargo update`: 12 transitive dependencies refreshed.

## [1.5.0] - 2026-07-19

### Added

- **`/btw` un-gated** (#7): a first-class command, no longer behind the `images`
  feature flag.
- **Split-screen `/btw` panel**: while a side answer streams the screen splits
  (main 60% / side 40%); Esc cancels and restores full width; nothing enters
  the transcript.
- **Priority preemption** (#18): a `/btw` submitted mid-generation pauses the
  running task, answers, then re-runs the interrupted step. Questions typed
  during tool execution answer at the next boundary; a `/btw` during a streaming
  answer joins a FIFO queue (cap 20, drop-oldest).

### Changed

- OpenClaw is vendored as a reference submodule (`refs/openclaw`, shallow,
  CI-skipped) for the side-question design.

## [1.4.0] - 2026-07-19

### Added

- **Worker-thread architecture** (#12): TUI turns run on a worker thread, so the
  prompt stays live during generation — type and queue the next message; queued
  lines join between tool rounds or start the next turn.
- **`/subagent <task>`** (#10): delegates to a sidechain run of the same model
  with full tool access; only the final report returns, and the sidechain's KV
  cost is rolled back.
- **Persistent memory** (#2): `/remember [user] <text>` appends dated notes to
  project or user `MEMORY.md`, loaded into session-start context.
- **`/resume` and `/tag`** (#2): a numbered recent-session picker with tags and
  last prompts, backed by a bounded-read session `meta` trailer (older files
  still load).

## [1.3.0] - 2026-07-19

### Added

- **`/hooks`** (#8): command hooks (PreToolUse / PostToolUse / Stop) from
  `~/.plank/hooks.json` + `./.plank/hooks.json`.
- **Bash sandbox** (#17): opt-in Seatbelt sandboxing for model-initiated shell
  commands (`--sandbox` or `sandbox.json`), writes limited to cwd/temp plus
  `writablePaths`, with `[sandbox blocked: ...]` hints on denials.
- **`/btw`** (#7): first cut, gated behind the experimental `images` flag
  pending the model-format investigation (#18).

## [1.2.1] - 2026-07-19

### Added

- README "Model download" section with an animated demo of the first-run
  download UI (resume support, the 96 GB RAM guard, headless behavior).

## [1.2.0] - 2026-07-19

### Added

- **Layered compaction** (#3): microcompact first (clear old tool-result
  bodies, zero model cost), then structured summarization, with recently read
  files re-attached across the boundary.
- **`/skills`** (#9): markdown `SKILL.md` templates become slash commands with
  `$ARGUMENTS` substitution; `~/.plank/skills` overlaid by `./.plank/skills`.

## [1.1.0] - 2026-07-19

### Added

- **`!` commands** (#4): `!<command>` runs a shell command immediately in both
  UI paths, no model round-trip, output stays in the UI.
- **MCP `instructions`** (#14): a server's initialize `instructions` are
  injected into the system prompt alongside its tool schemas.
- **Parallel git context** (#13): the five session-start git commands run
  concurrently.
- **`docs/SYSTEM-PROMPT.md`** (#5) and a static/volatile prompt-boundary guard
  (#15) that keeps per-session bytes out of the cached prefix.

## [1.0.1] - 2026-07-19

### Fixed

- **#1** Text selection copies to the clipboard (pbcopy + OSC 52); the copy
  path had read a cleared frame buffer.
- **#11** Invalid DSML tool calls no longer leak raw tags; error banners render
  bold red in both the REPL and TUI.
- **#6** The TUI output log is scrollable during generation, with a
  jump-to-bottom hint.
- Status bar: the context gauge updates live during a turn, and elapsed time
  counts the whole tool loop.

### Added

- **C-parity** (#12): the streaming `edit` old-selector preflight aborts doomed
  edits mid-generation with the C's exact error text; malformed and incomplete
  DSML tool calls feed the C's `invalid DSML tool call:` payload plus the syntax
  reminder; greedy (argmax) sampling runs inside DSML stanzas (❄️ indicator);
  and the engine tuning CLI flags are exposed (`--mtp*`, `--prefill-chunk`,
  `--quality`, `--warm-weights`, `--ssd-streaming*`, `--simulate-used-memory`,
  `--dir-steering-*`, `--backend`).

## [1.0.0] - 2026-07-19

Opens the v1 beta channel and promotes v0.9.9 to stable. No functional changes.

## [0.9.10] - 2026-07-19

### Fixed

- Homebrew installs could not load any model: the Metal kernel sources were
  resolved from a compile-time CI path. The kernels now ship in the bottles
  (`share/plank/metal`) and resolve at runtime (`DS4_METAL_DIR` override, then
  the build path, then the exe-relative share dir); the engine-open error now
  reports missing kernels instead of blaming the model file.

## [0.9.9] - 2026-07-19

### Added

- **C-parity byte-diff tests** (`tests/c_parity.rs`): the tools prompt, DSML
  syntax reminder, system-prompt reminder framing, tool-result framing, and
  datetime context line are byte-compared against committed fixtures on every
  test run, and — when the `ds4-ref` submodule is present — against the string
  constants decoded straight out of `ds4_agent.c`. Regenerate fixtures with
  `PLANK_REGEN_FIXTURES=1 cargo test`. The first run caught a real parity
  break: Rust's `\` string-literal continuation strips the next line's leading
  whitespace, which had silently deleted the indentation in the anchored-edit
  example and in every JSON tool schema of the system prompt. The schema
  section now ships as `src/resources/tools_prompt_after_edit.txt` via
  `include_str!` so the bytes are what the model was trained on.
- **`FINDINGS.md`**: a catalog of the wire-format nuances the port must
  preserve (DSML fullwidth bars, dual system-prompt tokenization, KV splice
  of sampled reply tokens, …) and the environment gotchas (macOS 15 SDK,
  Homebrew channel-by-major, download-resume 416 trap, …), so they are
  discovered once instead of per-session.
- **Upgrade cache maintenance** (`src/upgrade.rs`): on the first launch after
  a version change, plank classifies the transition from the version marker
  in `~/.plank/version` and clears exactly the caches the new binary can no
  longer trust — a minor bump drops the sysprompt KV checkpoint, a major bump
  (or downgrade, or missing marker) also drops the image cache. Session
  transcripts are never touched, and everything removed is rebuilt on demand.

- **MCP client** ported from the ds4 `mcp-support` branch: stdio MCP servers
  listed in `./.mcp.json` (or `--mcp-config FILE`) are spawned at startup and
  their tools exposed to the model as `mcp__<server>__<tool>`. A server's
  optional `primaryTools` list keeps the system prompt small: unlisted tools
  appear only in a compact directory and are described on demand via the new
  `mcp_describe` tool.
- **Ratatui full-screen UI** for interactive sessions. Uses the alternate
  screen buffer so block-based terminals like Warp render plank cleanly. Draws
  a scrollback area, a pinned input line, and a reverse-video status bar, with
  the logo shown inside its own scrollback.
- **True-color logo** rendered from `resources/logo.png` via the `logo-art`
  crate. The near-white background is keyed to transparent, and the download
  splash centers it, sized to the terminal.
- **Real ds4 inference engine** via FFI (`-m/--model`), built from the
  `ds4-ref` submodule on macOS (Metal backend). Kept behind an `Engine` trait
  with an `EchoEngine` fallback when no model is loaded.
- **System-prompt KV cache** reuse across turns: the live session is kept
  alive so only the new suffix is prefilled, and the progress bar reflects the
  cached prefix.
- **System-prompt cache warm-up** at startup ("Updating system prompt cache...")
  with a disk checkpoint (`sysprompt.kv`) fingerprinted by model + system
  prompt, so a fresh launch restores the prefilled KV instead of recomputing it.
- **Live progress/status display**: a prefill progress bar (filled arrows in
  magenta, matching the C agent) and a generation status line (tokens, t/s,
  context usage).
- **Context compaction** with the durable-summary + verbatim-tail rebuild, plus
  automatic triggering under context pressure.
- **Session persistence**: save/load/list/switch/delete with SHA-1 identities
  and history rendering (`/save`, `/list`, `/switch`, `/del`, `/history`,
  `/strip`).
- **Tool suite**: file read/more/write/list, edit with `[upto]` anchoring,
  search, synchronous and async bash jobs, and browser web tools
  (`google_search`, `visit_page`).
- **Streaming DSML tool-call parser** and tool-call visualization (banners for
  bash/read/edit/diffs), suppressing raw markup from display.
- **Markdown/token rendering** with syntax highlighting and gray thinking text.
- **Trace logging** (`--trace`), SIGINT-based generation interrupt, and a
  headless mode (`--non-interactive`) with the stdin quiet-window protocol.
- Default context window of 1M tokens (`1048576`), displayed as `1.0M`.
- **Automatic model download.** With no `-m`, plank looks for
  `~/.plank/ds4flash.gguf` and, if missing, offers to fetch the DeepSeek V4
  Flash GGUF from Hugging Face. The download runs on a Ratatui alternate screen
  (so it repaints in place everywhere, including Warp) with a red gauge and a
  rotating series of 200 "downloading alien/genius intelligence" one-liners.
  Resumable via `curl -C -`; the prompt defaults to yes; curl runs in its own
  process group so cancelling never touches the parent shell.
- **RAM guard.** plank refuses to download or load the model on machines with
  less than 96 GB of physical RAM (the recommended minimum for this quant).
- **`docs/ARCHITECTURE.md`** describing the module layout and data flows.

### Notes

- Ported functionality-by-functionality from the `ds4_agent.c` reference
  (tracked as the `ds4-ref` submodule), not line-by-line.
- Web-tool approval currently reads stdin; a TUI modal is a follow-up.

## [0.1.0]

- Initial commit: plank, a Rust port of the ds4 agent, with README and logo.
