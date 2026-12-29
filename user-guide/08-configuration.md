[← Context](07-context.md) · [Index](README.md) · Next: [Extending plank →](09-extending.md)

# 8. Configuration

## Precedence

Each layer overrides the one before it:

```
built-in defaults → ~/.plank/settings.json → ./.plank/settings.json → environment → command-line flags
```

The rule of thumb: **`settings.json` holds preferences, flags hold per-run choices.**

## `settings.json`

Hierarchical like the MCP config: `~/.plank/settings.json` applies everywhere, `./.plank/settings.json` in the working directory overrides it key by key. Everything is optional — the file need not exist, and any subset of keys works.

```json
{
  "engine": { "model": "qwen4fast", "threads": 8,
              "backend": "metal", "power": 80, "ctx": 262144 },
  "ui":     { "respectGitignore": true, "popupRows": 15, "indexRefreshSecs": 5,
              "historySize": 512, "showToolCalls": false, "showToolResults": false,
              "showThinking": true, "notifications": "always", "notifyAfterSecs": 10 },
  "safety": { "sandbox": true, "btwSuspend": true },
  "mcp":    { "timeoutSecs": 30 },
  "ask":    { "maxOptions": 7 },
  "update": { "check": true },
  "agents": { "autoRoute": true, "maxParallel": 32 },
  "git":    { "signCommits": true },
  "worktree": { "sparsePaths": ["src", "docs"],
                "symlinkDirectories": ["target"], "isolateAgents": false }
}
```

Edit it in-session with `/config` (an interactive form) or one key at a time:

```
/config ui.showThinking false
```

Changes write `./.plank/settings.json` and apply immediately. The one-key form behaves the same in the TUI and in the plain REPL; only a bare `/config` opens the interactive form.

### `engine`

| Key | Default | What |
|---|---|---|
| `model` | the catalog `default`: `leanqwen` on the beta, `qwen4fast` on stable (or `default` in `engines.local.json`) | an engine name from `engines.json`, or a model file path (`~` expanded). Same as `-m`. |
| `threads` | engine default | worker threads. Same as `-t`. |
| `backend` | platform default | `metal`, `cuda`, or `cpu`. Same as `--backend`. |
| `power` | unset | GPU power cap percent. Same as `--power`. |
| `ctx` | 1048576 | context window in tokens. Same as `-c`. |

### `ui`

| Key | Default | What |
|---|---|---|
| `respectGitignore` | `true` | whether `@` completion honours `.gitignore` for untracked files |
| `popupRows` | 15 | rows the `@` completion popup offers |
| `indexRefreshSecs` | 5 | how long the file index is trusted before a rebuild |
| `historySize` | 512 | prompt history entries retained |
| `showToolCalls` | `false` | show the model's `🛠️` tool-call banners |
| `showToolResults` | `false` | echo tool result text into the scrollback |
| `showThinking` | `true` | render thinking (dimmed) in the scrollback |
| `notifications` | `always` | `always`, `unfocused`, or `never` |
| `notifyAfterSecs` | 10 | minimum turn duration before a completion notification |
| `crtOff` | `true` | CRT power-off animation on clean TUI exit |
| `reducedMotion` | `false` | collapse every animation to a static fallback |
| `screensaver` | `1m` | idle delay before the screensaver: `1m`, `2m`, `5m`, `never` |
| `screensaverFace` | `matrix` | which screen it shows: `matrix`, `starfield`, `minions`, or `random` for a coin flip each time |
| `easterEggs` | `true` | whether the arcade commands exist at all |
| `builtinEditor` | `true` | `Ctrl-G` uses the built-in editor; `false` shells out to `$EDITOR` |

None of `showToolCalls`, `showToolResults`, or `showThinking` change what the model receives — only what you see.

### `safety`

| Key | Default | What |
|---|---|---|
| `sandbox` | on (macOS) | default for the bash write sandbox. Same as `--sandbox` / `--no-sandbox`. |
| `btwSuspend` | `true` | default for `/btw` mid-generation suspend |

### `tools`

| Key | Default | What |
|---|---|---|
| `tools.editUpto` | by model | whether the edit tool takes `[upto]` anchored old text and the prompt teaches it. Unset, it is off for Qwen4 and on for Gemma. Changes the system prompt, so it takes effect in a new session. |
| `tools.bashNotify` | `false` | wake the model when a bash job it left running finishes, instead of having it poll with `bash_status`. Adds one sentence to the system prompt, so it takes effect in a new session. See [Background jobs](05-tools.md#background-jobs). |
| `tools.loopGuards` | `true` | arm the loop guards (`/loopguard` flips it for the session) |
| `tools.noProgressGuard` | `false` | also stop a turn that generates 32 KB of output without changing a file. Requires `tools.loopGuards`; see [The no-progress budget](04-slash-commands.md#the-no-progress-budget). |
| `tools.recall`, `tools.fanout`, `tools.runCode` | `true` | offer the `recall`, `fanout` and `run_code` tools to the model |
| `tools.remember` | `true` | offer the `remember` and `forget` tools, which write memory to disk for the next session. See [Memory](07-context.md#memory). |

### `context`

| Key | Default | What |
|---|---|---|
| `context.microcompact` | `true` | let micro-compaction clear old tool-result bodies in place to reclaim context. `/mc off` is the session equivalent. |
| `context.shortReminder` | `true` | make the system-prompt reminder plank re-injects every 50K tokens the short form: tool-call syntax, tool names, and a pointer to the original prompt. `false` re-injects the whole tools prompt as the C reference does. |
| `context.resumeAcrossCompaction` | `false` | when a reply runs into the context window, compact and continue it in the same message instead of ending the turn cut short. The summary reads the start of the reply and the model carries on from its last words; the reasoning budget spans the whole reply. Experimental: checked on Gemma 4 E4B, off by default for now. |

### `memory`

| Key | Default | What |
|---|---|---|
| `memory.autoExtract` | `true` | queue the extraction pass at the end of turns with no tool calls; it runs at the next idle moment and a typed prompt interrupts it. It costs a generation and a KV snapshot each time, at idle. |
| `memory.extractEveryNTurns` | `1` | run the pass only every N eligible turns; `0` is treated as `1` |
| `memory.budgets` | `4096` / `4096` / `6144` / `2048` | bytes of `user`, `feedback`, `project` and `reference` entries rendered into context. Hand-edit only; not exposed in `/config`. |

### `mcp`, `ask`, `update`, `agents`

| Key | Default | What |
|---|---|---|
| `mcp.timeoutSecs` | 30 | how long an MCP server has to answer before it is considered dead. Raise it for a slow-starting server — one that misses the deadline is dropped along with all its tools. |
| `ask.maxOptions` | 7 | most options the `ask` tool may offer in one question (minimum is fixed at 2) |
| `update.check` | `true` | check GitHub Releases at startup for a newer version |
| `agents.autoRoute` | `true` | let the model pick a subagent definition on its own |
| `agents.maxParallel` | 32 | how many subagents may run at once (capped at 32) |

### `git`

| Key | Default | What |
|---|---|---|
| `signCommits` | `true` | ask the model to end each commit message it writes with a blank line and `--Co-Authored by Plank (https://plank-agent.dev)`. Set it to `false` and commit messages follow your repository's conventions and nothing else. |

### `kvcache`

How long plank keeps the KV snapshots under `~/.plank/kvcache/`, and how much disk they may occupy in total. Ages are measured from a blob's last use, so a checkpoint you keep hitting never expires.

| Key | Default | What |
|---|---|---|
| `ttlSessionDays` | 14 | days a session's KV payload survives after its last use. Expiring one costs a re-prefill of that conversation the next time you resume it, nothing more. |
| `ttlTierDays` | 30 | days a system-prompt or project-context checkpoint survives after its last use. These are the expensive ones to rebuild, so they get the longer window. |
| `maxBytes` | 21474836480 (20 GB) | hard ceiling on the whole cache. Once the age-based pass is done, anything still over budget is evicted least-recently-used first. `0` means no ceiling. |

Three things always survive both passes: anything you have pinned in `/kvcache`, the chain the current launch is actually using, and any checkpoint that something newer still builds on. A budget is a target rather than a licence, so if everything left is protected plank stays over budget instead of deleting something it should not.

### `worktree`

| Key | Default | What |
|---|---|---|
| `sparsePaths` | `[]` (everything) | cone-mode sparse-checkout paths for a new worktree. Worth setting for a repository large enough that a second full checkout is painful. |
| `symlinkDirectories` | `[]` | directories linked from the main checkout instead of duplicated, e.g. `target` or `node_modules`. A name that could climb out of the worktree is ignored. |
| `isolateAgents` | `false` | give every subagent its own throwaway worktree. Off because a checkout per agent costs disk and time, and the work then has to be merged back; turn it on per-definition with `isolation: worktree` instead if only some need it. |

### Two things the file deliberately will not do

- **No secrets.** `./.plank/settings.json` sits inside your working tree and is easy to commit by accident, so there is no API-key setting. Keep keys on `--api-key` or the provider's environment variable.
- **No per-run choices.** `--prompt`, `--ui`, `--ui-remote`, `--trace`, `--chdir`, `--seed`, `--worktree`, and the serve/control options describe one invocation, not a preference, so they have no settings key.

### When it goes wrong

A broken settings file never stops plank from starting. Malformed JSON, a wrongly-typed value, an unknown key, an unrecognised backend name — each falls back to that key's default. (The same bad name passed to `--backend` *is* an error: a flag is an explicit instruction, a config file is a preference.)

Because a settings file can quietly move you off Metal or shrink the context — both of which show up only as "plank got slow" — plank prints one startup line naming what is in force, listing only settings actually in effect. With no settings file, or one that changes nothing, there is no line at all.

One limitation: settings come from the directory plank launches in, so project settings do not follow `--chdir`.

## Command-line flags

`plank --help` prints the full list. The ones you are most likely to want:

### Model and engine

| Flag | What |
|---|---|
| `-m, --model NAME\|PATH` | run a named engine (`leanqwen`, `qwen4fast`, `qwen4`, `gemma4-e4b`, `gemma4-12b`, `flint`, `inkling2`, `inkling2-fast`, `nemochonk-nano`, or one of yours from `~/.plank/engines.local.json`) with its companions, or load a GGUF file on its own |
| `--model:NAME` | run a named engine, and fail rather than read `NAME` as a path |
| `--pick-engine` | open the engine menu at launch even when the selected engine is installed |
| `-t, --threads N` | worker thread count |
| `--backend NAME` | `metal`, `cuda`, or `cpu` |
| `--metal` / `--cuda` / `--cpu` | the same, as switches |
| `--power N` | GPU power cap percent (1..100) |
| `-c, --ctx N` | context window in tokens, or with a `k`/`m` suffix: `-c 128k`, `-c 1m`. Without it, Gemma and Flint open the model's own window when its KV fits in half of RAM, else the window a third of RAM holds |
| `-n, --tokens N` | maximum tokens to generate (default 50000) |

### Sampling and reasoning

| Flag | What |
|---|---|
| `--temp F` | temperature (0..100) |
| `--top-p F` | nucleus threshold (0..1) |
| `--min-p F` | minimum-probability threshold (0..1) |
| `--seed N` | RNG seed |
| `--think-low` (default) / `--think` / `--think-max` / `--nothink` | reasoning effort |

### Session and mode

| Flag | What |
|---|---|
| `-p, --prompt TEXT` | run one prompt and exit |
| `--ui MODE` | front end: `tui` (default), `console` (headless), `chart` (headless, prints only the live `/toks` chart) or `quiet` (headless, prints only a start and a finish note); `chart` and `quiet` need `-p` |
| `-sys, --system TEXT` | override the system prompt |
| `--chdir PATH` | change working directory before starting |
| `--worktree NAME` | start inside an isolated git worktree of this repository |
| `--worktree-pr N` | base that worktree on pull request N (implies `--worktree`) |
| `--trace PATH` | append a trace log |
| `--prefix-file PATH` | condition the session on scripted `USER:` / `ASSISTANT:` turns placed after the system prompt; see [Conversation prefix](#conversation-prefix). Wins over a profile's `prefix`. |
| `-h, --help [topic]` | help, optionally on one topic |

### Safety and extensions

| Flag | What |
|---|---|
| `--sandbox` / `--no-sandbox` | bash write sandbox (on by default on macOS) |
| `--disable-btw-suspend` | queue an in-pass `/btw` at the next boundary instead of suspending |
| `--mcp-config FILE` | local MCP config (default `./.mcp.json`) |
| `--hooks on\|off` | whether plugin and settings hooks run (default on); off also injects no `SessionStart` context |
| `--tools on\|off` | whether the model gets tools (default on); off sends no tools prompt, starts no MCP servers or WASM tools, refuses any tool call and skips the session-start context |

`--minimal-prompt` implies both `off`; an explicit flag wins whichever order you give them in.

### Speculative decoding

| Flag | What |
|---|---|
| `--mtp` | speculative decoding (multi-token prediction), on by default |
| `--mtp-off` | disable speculative decoding (target-only decode) |

Speculative decoding is **on by default** under one name, `--mtp`. It runs on the engines that have a drafter: `leanqwen` carries an MTP head inside its main file, `qwen4fast`, `qwen4` and `nemochonk-nano` use an MTP companion file (on stable, the two Qwen4 engines carry it in the main file too), and the Inkling engines use a DSpark one. The drafter proposes tokens ahead for the main model to verify, and only the prefix it agrees with is kept. A companion is offered for download through the same resumable path as the main model. Gemma and Flint have no drafter and decode one token at a time. `--mtp-off` turns speculation off explicitly. When speculation turns out not to run, the temperature you would have been sampling at is restored rather than left pinned at 0.

Verification is argmax, so proposals are only used at `--temp 0`; sampled decoding ignores them. The peak rates in the exit message are the way to check whether it pays on your own hardware.

### Directional steering

Steering pushes the model along a named direction stored in `~/.plank/models/vectors.json`, which `pt vectorize -n NAME` writes. It works on `leanqwen`, `qwen4fast` and `qwen4`, and on `nemochonk-nano` from v8.0.7.

| Flag | What |
|---|---|
| `--dir-steering NAME` | steer along the stored direction `NAME` |
| `--dir-steering-ffn F` | scale on the feed-forward output (-100..100); 1 when you name a direction and set no scale |
| `--dir-steering-attn F` | scale on the attention output (-100..100) |
| `--dir-steering-from all\|user` | `user` (the default) leaves the system prompt unsteered and starts at your first message; `all` steers every token. Setting an attention scale implies `all` |

`/steer` lists the stored directions, switches between them and changes the scale. A profile can set one too, with a `steering` block; see [Profiles](14-profiles.md).

### Removed engine flags

The ds4 C engine took a set of tuning flags that no engine plank runs today understands. They were removed with it and are now refused as unknown options: `--mtp-model`, `--mtp-draft`, `--mtp-margin`, `--mtp-confidence`, `--mtp-strict`, `--quality`, `--warm-weights`, `--ssd-streaming` and its `--ssd-streaming-*` companions, `--simulate-used-memory`, `--gpu-vram`, `--gpu-devices`, and `--dir-steering-file` (store the vector by name and pass `--dir-steering NAME` instead).

Remote, control, and provider flags are covered in [Remote and hosted engines](10-remote-and-providers.md).

## Environment variables

| Variable | What |
|---|---|
| `OPENAI_API_KEY` | key for `--provider openai` |
| `ANTHROPIC_API_KEY` | key for `--provider anthropic` |
| `HF_API_KEY` | Hugging Face token: model downloads authenticate with it and fetch four ranges in parallel |
| `PLANK_REMOTE_TOKEN` | bearer token for `--remote`, `--control`, and `plank remote` |
| `EDITOR` | editor for `Ctrl-G` when `ui.builtinEditor` is `false` |

---

Next: [Extending plank →](09-extending.md)

## Conversation prefix

`--prefix-file PATH` (or a profile's `prefix`) reads a file of scripted turns
and places them between the system prompt and the conversation, as if that
exchange had already happened. The model then continues in the manner the
turns demonstrate, which a local model follows more reliably than a rule
stated in a prompt:

```text
USER: Write terse answers.
This line is still part of the user turn.
ASSISTANT: Understood.
USER: Return code without an introduction.
ASSISTANT: I will return only the code.
```

A marker starts a turn only at the beginning of a line; the file must start
with `USER:`, alternate, and end with `ASSISTANT:`, or plank refuses to start
and says which line is wrong. The turns are read once at launch, are never
saved with a session or compacted, and apply to whatever session the run
starts or resumes. The format is the ds4 reference agent's `--prefix-file`.
