# What's new in plank

A short, human-readable highlight reel. For the full change list see the GitHub
releases and commit history.

plank ships on two channels, and the patch number is the channel: `X.Y.0` is
stable, anything above it is a beta on the way to the next stable. This page is
grouped the same way — what is in the beta now, then the stable releases behind
it.

## In the betas

Install with `brew install aovestdipaperino/tap/plank-agent-beta`. Everything
the betas below carried is in stable 7.0.0, and the 8.0.x betas start from
stable 8.0.0.

### 8.0.6

**Parallel sub-agents share one batch on Qwen4.** A block of `agent` calls
decodes as slots of one batch instead of one sub-agent after another, so the
weights are read once per step for all of them. A finished sub-agent runs its
tools while the others decode, and the last slot speculates with MTP.
**A force quit keeps your session.** The second Ctrl-C that force-quits a
stuck turn now saves the session and prints the stats table; during the
memory pass it quits normally, as Ctrl-D does.

### 7.0.9

**Flint joins the engines.** `plank --model flint` downloads Recursive's
Flint, a 40B mixture-of-experts model in NVFP4, and runs it on plank's own Rust
engine, with no C to build. On an M5 Max it decodes at about 165 tokens a
second on a short context, a little ahead of Ollama on the same machine up to
about 9K tokens of context. Its sessions are a family of their own, and plank
smooths over its tool-call habits: a repeated `path` on an edit is accepted,
arguments a tool does not take are named back to it, and job hints name the
tools to call. Gemma and Flint now open their model's whole window by default
when the KV fits in half of your RAM.

### 7.0.8

**Sub-agents fan out wider.** Against an online provider, plank now runs up to
32 sub-agents at once by default, where it used to stop at 4. The
`agents.maxParallel` setting accepts up to 32, and lowering it is the way out if
your provider starts rate limiting a wide fan-out. A local model still runs its
sub-agents one at a time.

### 7.0.7

**Repro dumps show the prefills.** A `/repro` dump now lists every prefill the
engine did, from the warm-up before the first turn onward: how many tokens each
one processed, how much of the context was reused, and when nothing was reused.
Micro-compaction passes now only fire when they give back enough of the
transcript for their position, which cuts down the repeated rebuilds they caused.
A dump also carries the build's commit, so a report can be matched to the code
that produced it.

### 7.0.6

**A stuck turn stops itself.** A turn that kept re-issuing the same blocked
tool call, slipping one real call in between each try, could run on far longer
than it should before you noticed. The loop guard now ends the turn once a call
has been refused several times over, whether or not those tries are back to
back.

### 7.0.5

**A buddy on the prompt.** `/buddy on` puts a small animated character on the
rule above the prompt while plank waits for you, in kitty, Ghostty and Warp.
Buddies come from the public plank-buddies repository (the first is the
minions); `/buddy install` picks another, which replaces the one you had, and
`/buddy off` sends it away.

**Hints while you work.** `/hints on` asks the model for an occasional one- or
two-sentence aside on the idea behind what it just did: why something failed,
a trade-off, how to check it.

**Long conversations hold up at the edge of the window.** A conversation that
fills the window can still be compacted; a tool call the window cuts off is
dropped and retried instead of reported as malformed; a pasted message too
big for the window is refused rather than stuck in the session; and, behind
`context.resumeAcrossCompaction`, a reply the window cuts off carries on after
compaction mid-sentence.

**Scripted conversation prefixes.** `--prefix-file`, or a profile's `prefix`,
places example turns before the conversation so the model continues in their
manner.

**DeepSeek and Qwen edit with exact text.** Anchored `[upto]` edits are now
opt-in for those models, as in the C reference; Gemma keeps them.

### 7.0.4

**Profile sessions answer the first prompt from the cache.** Starting plank
with `--profile` restored the cached prompt and then threw it away on the
first prompt, re-prefilling well over 10k tokens, because one trailing
newline made the warmed prompt differ from the one the turn built. The
first prompt now reuses what startup restored.

### 7.0.3

**A long provider session compacts instead of failing.** plank undercounted
a provider's prompt (four bytes a token, tool schemas left out), so on a 32K
vLLM model it could ask for more output than the window had left and get the
whole request refused, and it compacted too late. It now learns the real
count from what the server bills, retries a refused request without the
output cap, and compacts and retries the pass when the prompt alone no
longer fits.

### 7.0.2

**Self-hosted models size themselves.** Point `--provider openai` at vLLM,
llama.cpp, LM Studio, Ollama or OpenRouter and plank reads the model's real
context window from the server, and its output cap where one is reported, so
the gauge is right and a 32K vLLM model stops rejecting every request. The
same startup call checks the key and the model name: a typo fails at once,
with the models the server does have, instead of at the first turn.

**Steering directions have names.** `--dir-steering NAME` picks a direction
stored for the model by `pt vectorize -n NAME`, `/steer` lists them and
switches between them with the session resumed, and a profile can pair a
direction with its recommended model. Engines no longer carry steering.

### 6.2.2

**Profiles speak in their own verbs.** The status-bar word that says what the
agent is up to can now come from the profile: `verbs` replaces plank's
vocabulary, `additionalVerbs` adds to it, as one list or sorted by moment
(thinking, generating, running a tool, reading the context, and the rare fun
one). d3v1l schemes and smites, EAP muses and versifies, HAL computes and
actuates.

### 6.1.2

**The GPU hand-off works through pipes.** Every command plank runs gets
`PLANK_GPU_YIELD_FILE`; a tool that cannot get the GPU writes one line there,
and plank runs the unload, re-run and reload cycle whatever the exit status,
so `mex post.md 2>&1 | tail` works. `mex` 0.2.4 writes it, and stops a post
conversion before uploading.

**The model can suspend itself.** A `bash` call with `suspend_model="true"`
unloads the model before the command and reloads it afterwards, for a command
known to need the GPU. Pressing Esc never starts a hand-off.

### 5.1.5

**`cargo`, `npm` and `go` work under the sandbox again.** A build that had to
fetch a dependency was denied with a bare `Operation not permitted`, because
the sandbox let a model-chosen command write the project and temp dirs and
nothing else — while every package manager writes a machine-wide cache outside
the project by design. Those caches are writable now. Directories on your
`PATH` are not: `~/.cargo/bin`, `~/.local/bin` and `/usr/local/bin` are
withheld and granted on request, the same prompt `~/.plank` has always used,
because a binary installed there is one you later run. So `cargo install` asks
instead of failing, and `cargo build` no longer depends on every crate
happening to be cached already.

**`/init` is not a loop.** Its phases re-read and re-survey the same tree by
design — the interview, the survey and the write all revisit it — which is
exactly the pattern the loop guards refuse, so a setup run the user asked for
could be blocked mid-phase for following its own prompt. `/init` now runs with
the guards suspended for the duration of that turn, and only that turn; a
`/loopguard` you typed yourself still wins.

**A headless `-p` run says how long it took.** `plank -p ...` closes with
`total time: 8.4s` on stderr. Stdout is untouched, so anything piping the reply
sees exactly what it saw before, and `--ui chart`'s chart and `--ui quiet`'s
single line of notes stay as they are.

### 5.1.2

**Sentences no longer finish themselves when a tool returns.** The TUI renders
streaming markdown on a bounded cadence, so highlighting a long code block does
not cost a re-render per token. The tail that cadence deferred was only
committed when the next token arrived — and a model that stops writing to open
a tool call sends no next token. So the last few words of a sentence sat off
screen for as long as the tool ran, and the sentence appeared to complete
itself once the result came back. The deferred tail now goes out on the draw
clock instead, in the main transcript, the `/btw` panel and every sub-agent
view.

### 5.1.0

**plank runs DeepSeek V4.1 Flash.** It is a model family of its own rather than
a V4 revision: its own weights and tokenizer, its own tool-call spelling, and
its own `.ds41.kv` transcripts, which never mix with V4's. You reach it by
pointing `-m` at a V4.1 GGUF; the family, the dialect and the paths all come out
of the GGUF's own architecture field, so there is nothing to declare. V4 stays
the model plank ships and offers to download. V4.1 also has a real reasoning
dial, 0 to 100, so on that family `low`, `medium` and `max` are just names for
the 25, 75 and 100 the model is told, `/think 40` works, and the footer shows
the number instead of the label.

**Two models that needed a flag now just work.** A model too big to sit in RAM
turns on SSD streaming by itself, printing the arithmetic it used, instead of
failing to open and telling you to go find `--ssd-streaming`. And a draft
checkpoint that does not match the model you loaded no longer stops the open:
plank retries without the drafter it chose for you and decodes target-only. A
companion you named with `--mtp-model` is still never dropped. While a
streaming model is loaded the footer carries a 💾, blinking while a pass runs.

**Qwen3.8-Flash-Next is back, and no longer optional.** It was retired when
upstream deleted its Metal kernels. Upstream has since merged Qwen3.8 Flash
Next properly and publishes the weights itself, so the family, the `--qwen`
flag, its dialect and its artifact set all return — and the old off-by-default
`qwen` cargo feature is gone with the reason for it. Every build serves it.

Two things changed while it was away. The BF16 n-grams and the MTP block now
live inside the main GGUF, so the `~/.plank/qwen.mtp.gguf` sidecar is gone and
`--mtp` speculates with no companion file. And Qwen is downloadable now:
`qwen.manifest` tracks it like any other set, so `--qwen` on a machine without
the weights offers the download instead of pointing you at a symlink you had to
make yourself. Your old `.qwn.kv` transcripts load again.

One limit worth stating plainly: Qwen runs text-only in plank. The vision
encoder exists upstream, but plank does not pass one, so `view_image` is
refused.

**plank gets out of the way when the Mac runs out of memory.** Under memory
pressure it releases the KV cache and the engine session at a turn boundary,
says so, and comes back to the same continuation when pressure clears, instead
of thrashing or being killed. The footer shows `⏸ paused: memory` while it
waits, so the pause does not read as a hang.

**`/toks` now charts prefill speed too**, beside generation speed on the same
rows, because the question a slow pass raises is whether it is prefill-bound or
decode-bound.

![/toks panel: two side-by-side braille line charts in the theme green. Generation speed on the left reads now 29.5, avg 32.9, min 26.9, max 45.9 tok/s; prefill speed on the right reads now 232.9, avg 440.0, min 42.8, max 2112.0 tok/s](assets/toks.png)

**Smaller things.** Diff cards are syntax-highlighted now rather than flat red
and green:

![An edit's diff card: added lines on green and the removed line on red, with Rust keywords, strings and function names highlighted inside both, line numbers down the left and a changed-word highlight on `&& !force`](assets/diff-highlighting.png) `!!` output opens in its own scrollable panel instead of scrolling
away inside the model's. Sub-agents you did not name are called alpha, bravo,
charlie instead of four identical `sub-agent` labels. Clicking the footer's
brain hides or shows thinking for the session without writing a setting.
`/hooks off` and `/skills off` are session master switches for hooks and
skills. And an interrupted model download resumes where it stopped rather than
starting over, which used to cost 88 GiB.

**One settings bug worth naming.** `/config tools.<key>` reported "saved" and
wrote nothing: the whole `tools` section was missing from the save path, so
nine settings including `bashNotify` quietly reset at every launch. All nine
persist now. The toggles that are deliberately session-only, the footer brain
and `/loopguard`, still cannot reach `settings.json`; `/mc` still can, because
that one is a real preference.

### 5.0.7

A sub-agent's progress belongs to the sub-agent. While one is working, the main
transcript's progress line now reads `Waiting… (for sub-agent <name> to
complete)`, and the live verb, clock, token count and tokens per second are
shown in that agent's own view, reached from the roster with `←` and `Enter`.
Before, the main transcript carried the sub-agent's counters and looked as
though it were the one generating.

### 5.0.6

Micro-compaction is on the footer now, as a wastebasket with a green or red
light, and double-clicking it turns the feature on or off for the session.
`/mc` does the same by typing, and both work mid-turn. The loop guards learned
two new shapes: reasoning that is drafting the answer — a numbered list of
findings, or the code — is stopped and told to write it as the answer instead,
and a cycle whose only variation is the list number is no longer invisible just
because it is not byte-exact. When a model fails to open, the error now says
why: a dangling symlink names the target that is gone, a truncated install is
caught by comparing against the manifest, and a missing companion sidecar is
named. Repro dumps gained a table of every generation pass, which is how the
two guard changes above were found.

### 5.0.5

`/toks` charts the generation speed: a braille line in the theme green, one
sample per second of decoding, in the same dismissable panel as `/usage`. Type
it during a turn and it redraws on every status tick, so you can watch the
rate move while the model types.

`/exit` works mid-turn too now: it asks
`[y/N]`, then interrupts the turn and leaves once it stops. Under the hood the
loop guard's reasoning budget scales with the context window instead of
stopping at a fixed 16 KiB, after it was caught cutting off a long design that
was not looping.

### 5.0.4

The expert-routing glyph moved from the status bar to the window title, and a
`/init` you type mid-session no longer clears the conversation; only the
startup AGENTS.md offer does.

### 5.0.3

Turn on `tools.bashNotify` and a `bash` job the model leaves running wakes it
when the job exits, once per job, never over a line you are still typing.
`/jobs` and the `⧗ N jobs` footer segment show the live job table, also
mid-turn. The same release fixed a cache regression where every tool call
under speculative decoding re-read the whole conversation.

### 5.0.2

The write tool got a proper preview: a `Writing <path>` header, five lines of
the file, then a live `… N lines` counter that ticks as the file streams and
settles on a `└ N lines` summary. `/usage` typed during a turn opens its panel
instead of spilling into the scrollback, and the rotating tip moves onto its
own line while the agent works. If you never want the AGENTS.md offer in a
folder, "Don't ask for this folder" now records that.

## Stable releases

### 8.0.0

**Qwen4 is the default, on plank's own engine.** Qwen4-35B-A3B runs on a Rust
engine written for plank, on Metal on a Mac and on CPU threads elsewhere.
`qwen4fast` (63 GB, Q4_K experts) and `qwen4` (80 GB, Q8_0 experts) download
from the engine menu. Qwen4 drafts ahead with the MTP head built into its own
file: on an M5 Max that takes `qwen4fast` from about 83 to about 115 tokens a
second, and greedy output stays identical token for token. Its 38 GB n-gram
table is read from disk rather than held in memory, so it needs far less RAM
than its size suggests.

**Steering is back.** `--dir-steering`, `/steer` and profile `steering` blocks
work again, now on Qwen4, on both the CPU and Metal.

**DeepSeek is gone, and so is all C.** DeepSeek V4 and V4.1, their DSML
tool-call dialect, the ds4 engine and its plugin process, and Qwen3.8 are no
longer supported. Every engine plank runs is Rust: Qwen4, Gemma 4, Flint and
Inkling 2. Old DeepSeek transcripts stay on disk untouched.

**Since 7.0, also:** Esc Esc and `/rewind` to go back to before a prompt,
`/undo` for the files the agent changed, a git guard for risky commands, a write
sandbox for `write`, `edit` and `bash`, Flint and Inkling 2 as native engines,
and conversation prefixes. The full list is in the changelog.

**macOS only, for now.** v8 publishes no Linux or Windows builds and no longer
tests them in CI.

### 7.0.0

**Gemma 4 runs plank, and it fits on a laptop.** Every model plank ran until
now needed a 96 GB Mac. Gemma 4 E4B is a 5 GB download, and the 12B a 7 GB
one, on an engine plank carries itself: written in Rust, no C to build, Metal
on a Mac and the CPU anywhere else. Tools, thinking, sessions, sub-agents and
memory all work as they do on DeepSeek. Try it with
`plank --model gemma4-e4b`. With no `-c` the window sizes itself from your
RAM, up to the full 128K tokens on a big Mac.

**A menu to pick your engine.** When the engine you would run is not on disk,
plank lists them all instead of offering one download, and dims the ones this
machine cannot run with the reason beside each. Pick one and it downloads in
the background while you watch; `/engines` brings the menu back from a
running session. Set `HF_API_KEY` and downloads authenticate and run four
connections at once.

**Edits survive a model copying line numbers.** A small model reading a file
tends to paste `read`'s line numbers into an edit, which can never match.
plank now retries without them and tells the model it did.

**tdk shows Gemma's tool calls** as banners, like every other dialect
(tdk 0.7.0).

### 6.2.0

**A tool call can open a real editor and wait for it.** Until now a WASM
component could draw a screen, but nothing could hand it the session in the
middle of a tool dispatch and get it back afterwards. It can now: the component
takes over the TUI modally, the way the `ask` panel does, and the tool call
reports what happened in its own result rather than through a notice that
arrives later. That is what makes the next two things possible.

**`edit_csv` opens a spreadsheet you actually edit.** The model names a file,
you get a real table with column separators, and the tool learns what changed
from the counts rather than from a description. A row delete asks first.

**Grids: an MCP server's data, edited and written back.** A profile can route a
server's frame resources to a component. plank strips them out before the model
sees them, stages them, opens the editor, and writes what you saved back to the
server itself, keeping each grid's shape and name across the round trip.

**The spinner verb's animation follows what plank is doing.** It used to sweep
the same way whatever was happening. Now prefill sweeps fast and
left-to-right, generation and thinking keep the familiar slower right-to-left
sweep, and while a tool runs the verb stops travelling altogether and pulses as
a whole, because a tool dispatch produces nothing token by token and nothing
should look like it is moving along the text.

**The window title says READY with a blinking cursor.** The log icon is gone
and the idle title ends in a block blinking at the Commodore 64's rate, 400ms
on, 400ms off. Both the idle and the loading title carry the running profile's
name, so a profile no longer loads as itself and then goes ready as Plank.

**Memory is filed per profile**, a profile's shimmer sweeps toward its own
colours rather than always toward plank's green, and a profile's bundled
component is offered for trust once at launch instead of needing a typed
command.

**Report panels scroll with the wheel and the arrows.** The `!!` output panel
and every other report answered only PageUp and PageDown; a wheel gesture was
scrolling the output log hidden behind the panel, so nothing visible moved.

This release also promotes everything that shipped in the 6.1.x betas,
including the GPU hand-off through pipes and `suspend_model`.

### 6.1.0

**Models are named engines now.** plank used to know three model sets by
hard-coded file names. It now reads an `engines.json` catalog: each engine is
a main model plus its drafter and vision encoder, the catalog ships inside the
binary and refreshes from the repository once a day, and
`~/.plank/engines.local.json` lets you add your own. `plank --model ds41` or
`plank --model qwen` picks an engine with everything it needs, and
`--model:<name>` does the same but refuses to read the word as a path.
`--qwen` is gone in favour of `--model qwen`.

**Your model files get new names, and that is one way.** The first launch
renames `~/.plank/ds4flash.gguf` and its siblings to `ds4vision.gguf`,
`ds4vision.mtp.gguf` and `ds4vision.vision.gguf`, and the V4.1 files to
`ds41.*`. Nothing is downloaded again. An older plank pointed at the same
`~/.plank`, though, will not find its model any more and will offer to fetch
it, so upgrade every copy you run together. A bare `--model /some/file.gguf`
now loads just that file: no drafter or encoder is picked up beside it, so pass
`--mtp-model` for speculation, or describe the file as a local engine. Two
exceptions: a path that is the same file as a managed engine's main, including
through a symlink or hard link, selects that engine instead, and a `.ggd`
delta built on a managed engine's main inherits that engine's companions,
though the delta itself is never upgraded.

**Commands that need the GPU get it.** A command that cannot get the GPU
exits with status 75 and prints a line starting with `GPU not available`;
plank then unloads its model, runs the command again, reloads the model and
restores its cache, so the conversation carries on without a re-prefill. It
covers commands the model runs and the ones you run with `!` and `!!`. Every
command sees `PLANK_GPU_YIELD=1`.

**A profile can recommend a model.** `recommendedModel` names the engine a
profile works best with; plank uses it ahead of `engine.model` when its files
are on disk, never over `--model`. HAL recommends `qwen`.

**Local engines can name a `url`.** A role in `~/.plank/engines.local.json`
can add an `https://` url, a Hugging Face file page included, that plank
offers to download into its `path` when the file is missing.

`/stats` labels its rows `↑ input/prefill` and `↓ output/generated`.

### 5.0.0

Two models instead of one. plank now runs Qwen3.8-Flash-Next beside DeepSeek V4
Flash, which meant teaching it a second tool-call dialect, a second manifest,
and one honest name for the thing both models do differently.

🐦 **Qwen3.8-Flash-Next is a first-class model.** `--qwen` runs it: it reads
`~/.plank/qwen.gguf` and the PLE sidecar it requires from
`~/.plank/qwen.mtp.gguf`, both expected to be symlinks pointing at whichever
build you keep. The flag is only a shorthand for those two paths — everything
that actually differs for Qwen is decided from the model's own
`general.architecture`, so `-m some-qwen.gguf` behaves identically and an
explicit `-m` always wins.

🗣️ **It speaks its own dialect, and plank now understands it.** Qwen does not
write DSML. It writes `<tool_call>` / `<function=…>` / `<parameter=…>`, and it
expects JSON function schemas inside `<tools>`. Before this, every tool call it
made came back as `invalid DSML tool call` — a recorded session tried four
times and then told the user the harness was broken, which it was. Both the
prompt and the parser are ports of the C reference for that dialect, chosen
from the model the engine actually loaded.

⚡ **One name for speculative decoding: `--mtp`.** Multi-token prediction is one
idea with two mechanisms — DeepSeek speculates from its DSpark draft
checkpoint, Qwen from the MTP block inside its own main GGUF — so it is now one
flag and one switch. `/dspark` is `/mtp`, `--dspark*` are `--mtp*`, and both
the old `--mtp PATH` and `--ple PATH` are `--mtp-model PATH`, the companion
GGUF for whichever family is loaded. **This is a breaking change**: the old
spellings are gone rather than deprecated, so a stale `--mtp x.gguf` now fails
loudly with "unknown option" instead of quietly misreading the path.

🏷️ **The footer says which model you are talking to**: `(local:ds ⚡100%)` or
`(local:qwen ⚡100%)`. Two local runs in the same directory used to look
identical in the one place that answers that question.

📦 **Qwen has its own download and upgrade manifest.** `qwen.manifest` sits
beside `ds4.manifest`, with its own staging area and installed record; the two
sets share nothing on disk, because the invariant that makes an upgrade safe is
per-set — the manifest moves last, so its presence proves that set landed. An
install already on disk at the manifest's sizes is adopted rather than
re-downloaded, so nobody re-fetches 107 GB they already have.

🗂️ **One cache directory, two families.** Transcripts carry the family in their
extension (`.ds4.kv`, `.qwn.kv`) and share `~/.plank/kvcache`; existing `.kv`
files are renamed to `.ds4.kv` on first launch. The garbage collector is scoped
to the family you are running, so switching models no longer has each launch
evicting the other's KV checkpoints under one shared byte budget.

🗜️ **The model can ask to compact.** A `compact` tool lets it summarize the
conversation and carry on from the summary. It is told not to reach for it
unprompted — only you know whether the detail a summary drops still matters —
and plank still compacts on its own when the window gets tight.

🏷️ **Session names collide less.** The adjective and celebrity pools are 25%
larger, taking the name space from 3,750 to 5,828. When a name is taken, plank
now reclaims it if the session holding it is already past its TTL, instead of
appending a hex suffix. A live session is never deleted to free a name.

🔤 **Qwen's over-escaped angle brackets are decoded.** Qwen is taught to spell a
literal `</parameter>` as `&lt;/parameter>`, generalizes the rule, and escapes
every `<` it writes — so a task named `Shared<T>` showed as `Shared&lt;T&gt;`,
and worse, `write` put those six characters into your source file.

🔁 **The loop guards have a switch, and it works mid-turn.** `/loopguard off`
(or `/lg off`) silences every rung at once — the reasoning-cycle detector, the
think budget, the repeated-call guard, the no-progress budget, the advisory —
and unlike every other settings command it lands on the turn that is already
running, because the moment you want the guards out of the way is usually while
they are firing. The switch is session-only; it never touches your settings
file. A silenced guard keeps watching in the background, so turning it back on
mid-pass picks up the loop it had been counting rather than starting over. The
footer shows `🔁` while they are armed, and `♻ looping` when one has actually
caught something.

✨ **Speculative decoding is a switch too, and the footer says which state you
are in.** `/mtp on|off` turns speculation on and off between turns. Speculation
verifies its drafts by argmax, so it only runs at temperature 0: turning it on
pins the temperature there, and turning it off hands back the temperature you
were sampling at. `/temp 0.9` sets that temperature directly, and is refused
while `/mtp` is on rather than quietly switching speculation off behind the
marker that says it is running. The footer's slot shows `✨` with the live
tokens-per-step figures, or `🌡 0.60` when speculation is off.

🪵 **A debug session dumps a repro on the way out.** Run with `--debug` (or
type `/debug on`) and quitting writes `repro-quit-<timestamp>.md` by itself;
a panic writes `repro-panic-<timestamp>.md` with the last transcript the
session rendered. The state that triggered a bug is on disk whether or not
anyone remembered to type `/repro` first.

### 4.4.0

The 4.3.1 beta series became stable here. Most of it is about a turn that will
not end and a window that will not hold still.

🔁 **A reasoning loop can now actually be stopped, at any period.** Confirming
repeated copies by re-searching the tail needed four periods of window at once,
so the rung that stops a pass only ever saw cycles up to a quarter of the
window while the rung that warns reached half of it. A cycle in that gap warned
forever and never stopped: one saved dump ran a 2.4 KB cycle seventeen times
across 41 KB with the footer flagging a loop the whole way. The guard latches
the block it first matched and checks each further copy as it arrives, which
needs two periods instead of four and caps nothing. On that same dump it now
stops at 12.9 KB instead of running to 46.7 KB. A main turn that loops twice in
a row is also ended outright, the way a sub-agent already was, and a sub-agent
that loops twice is asked for its report rather than retrying forty rounds.
Guard stops are red lines on the main window whichever pass they happened in.

⌨️ **What you type during a turn holds still.** A queued prompt used to land in
the scrollback behind a prose notice and then scroll away while it waited. It
now sits in a region pinned directly under the status bar until the turn
absorbs it, and survives a resize. It also survives a *failure*: four ways out
of a turn used to drop the queued text while leaving its row on screen, so the
next queued prompt committed the stale row and the transcript disagreed with
the screen — and with a remote controller attached, remotely queued lines were
lost outright.

💬 **The question panel has a way out.** Every row in an `ask` panel used to be
one of the model's own options, so a question you thought was wrong left only
`Esc` — which tells the model to use its own judgment — or `Ctrl-C`. A
built-in **Chat about this** row now says "none of these, talk to me first",
and the model is told to stop and wait. plank's own confirmation panels do not
offer it, because that is not an answer they can act on.

👁️ **Looking at an image stopped sending the model after a flag that does not
exist.** plank reads images through the model in process, but with no encoder
loaded the `view_image` tool answered in the C reference's words, naming a
`ds4-agent --vision` flag. The model took that as an instruction, ran it,
failed, searched `plank --help`, and concluded vision was broken. An encoder
that fails to load is now reported at startup, and an image observation that
misses its transcript section is logged instead of passing silently as text
claiming a picture is attached.

📊 **`/usage` renders a session usage panel for local engines**, in the shape
the hosted providers use. Sub-agent panes hide raw tool banners in favour of
diff cards and activity lines, honour `showThinking`, and report live progress
instead of a frozen token count; the roster highlights the live main row, walks
with the arrow keys, and lets a finished row leave a minute after it ends.

🧹 Smaller, but each one bit: a DSML stanza whose opener ends at its bar parses,
and a pass emitting several stanzas stops at the first; a resumed window no
longer replays tool-result payloads no live turn would have printed; a frame
caches wrapped row heights instead of re-wrapping the whole transcript; a
linked worktree's git metadata is writable under the sandbox; and the system
prompt routes shell work to the native tools and carries guidance on how to
conduct itself in a git repository.

### 4.3.0

📉 **`/repro` grew up.** The dump names the session file it came from, copies
its own path to your clipboard, writes a sidecar per sub-agent sidechain, and
records each sidechain's console window. The debug console mirror became
opt-in behind `--debug` (with `/debug on|off` to toggle it mid-session), and a
console attached late is backfilled with the session and sub-agent streams so
far, including compacted and stashed transcripts.

🔴 **The status bar says when the model is looping**, a looping pass is dumped
automatically, and a turn ends after three fully refused tool stanzas — a
blocked tool call used to be unable to end a loop at all. With thinking hidden,
each tool round leaves a one-line record of what it ran, and the prefill
readout shows the time left.

### 4.2.0

🗒️ **`/init` runs quietly** — no tool banners, no `write` content preview, no
screen wipe — and reading `~/.plank` no longer raises a write-permission
question: a bash command made only of known read-only utilities, with no
redirect, runs without asking. The system prompt asks the model to narrate
between tool rounds, so a long tool-calling turn reads as progress.

### 4.1.0

⏱️ **A turn can no longer spend an hour repeating one thought.** This release
started from a measurement: a small feature request that finishes in minutes
elsewhere took plank two hours, and the transcript showed one thinking block of
149K characters in which three paragraphs repeated 263 times until the token
cap. The repetition guard that protected `/insights` now watches every
generation pass. Rerunning the same request after each fix took it from no
result in two hours to a tested change in 16 minutes; the numbers are in
`FINDINGS.md`.

Three fixes did most of that. Reasoning defaults to low effort now
(`--think` gives the old medium level back), which turned stuttering "maybe"
thoughts into numbered plans. `edit` understands CRLF files, so a
Windows-style source no longer fails every multi-line edit. And `search` skips
build output, so a search over `.` stops returning the `target/package/` copy
of every file ahead of the real matches.

📝 **`/memory` edits every memory file at once.** One buffer, each file between
markers naming its scope and path; on save it splits back along the markers and
writes only what changed.

📄 **`AGENTS.md` is the only instructions file plank reads.** `CLAUDE.md` is no
longer a silent fallback: an interactive start in a project with a `CLAUDE.md`
and no `AGENTS.md` links the one to the other and says so, and a project with
neither is offered `/init`. Headless runs do neither, and now save their
transcript (`--no-session` opts out).

🧭 **The system prompt gained a working style** — a plank-owned section outside
the byte-for-byte C parity base — telling the model to batch independent tool
calls, explore briefly then act, prefer the smaller of two plausible designs,
edit straight from search context, and stay inside the requested scope.

### 4.0.0

🖱️ **The prompt's phase cursor is drawn into the frame** instead of sent as an
OSC 12 escape, so it finally appears in Warp and every other terminal that
ignored the recolouring, and the terminal cursor comes back when you suspend to
a shell.

📦 **Model upgrades are driven by a versioned `ds4.manifest`.** It covers the
whole artifact set and is compared by one monotonic version, replacing the
Hugging Face tree scan. A newer version asks first, then a detached helper —
one per machine — streams each artifact into staging, verifying SHA-256 as it
goes and resuming a partial fetch; the set is installed at the *next* launch,
because a running plank has the model memory-mapped. Downloads show in the
status bar and can be cancelled from there.

🔢 **`--ctx` and `--session-ctx-size` accept a `k`/`m` suffix**, which is how a
context window is quoted everywhere else.

The 3.6 betas became stable here too:

🧮 **Context pressure is checked between tool rounds, not only between turns.**
A turn that reads, edits and tests its way through a dozen rounds fills the
window as it goes, and plank only asked whether it should compact *before* the
turn started. The check now runs at the top of every continuation round, on
both front ends, which is what the C reference does and what the port had
quietly dropped.

👁️ **Plank can see, and this time it is true.** The vision encoder had shipped
beside the model for a while, but the image path never actually worked: four
faults sat on top of each other. The Metal kernels for the vision model are
registered, the image path works, and it no longer double-frees.

### 3.6.0

The 3.5 beta series became stable here, led by a whole-codebase security review.

🔒 **The sandbox means what it says.** `write` and `edit` were never asked the
question the shell has always been asked, so a model could route around the bash
sandbox by choosing the file tool instead. Both now resolve their target through
one choke point and refuse anything outside the working directory, the temp roots
and your `writablePaths`. A project's `.plank/sandbox.json` can only *tighten*
the policy, so a cloned repository cannot switch your sandbox off, and
`plank serve` refuses a token-less bind off loopback unless you pass
`--insecure` on the server side. Reads stay uncontained by design.

🧵 **Every child process runs in its own group and is killed as a tree.** A
timed-out `sleep 600; echo ok`, a `cmd | tee` pipeline, an MCP server or a hook
no longer outlives plank, and Ctrl-C on a running command actually reaches it.

The betas that got here, newest first:

#### 3.5.3

🪟 **Every sub-agent streams into a console window of its own.** The debug-console
mirror showed you the main session; a sub-agent's reasoning went nowhere. Now each
one gets its own window, `plank:<session>:subagent-<n>`, numbered in the order they
start. A fan-out's slots are readable side by side instead of interleaved into a
single stream, and each window retires when its sub-agent finishes. Both shapes are
covered: the serial sidechain a single `agent` call runs, and the concurrent
fan-out of a whole block. Needs tdk 0.2.1 or newer.

🧊 **A malformed tool call no longer freezes the debug console.** One bad DSML
stanza used to kill the window for the rest of the session: it rendered nothing
further while plank itself recovered, fed the error back to the model and carried
on. The freeze was right for plank, whose renderer lives for one pass, and wrong
for a console window, whose renderer lives for the whole session — it is now
opt-in, so the window keeps rendering after the error line.

🔖 **`--version` reports the commit it was built from.** `plank --version` prints
`plank v3.5.3 BETA (971c5fba3178)`, with `-dirty` appended when the build had
uncommitted changes, so a bug report names an exact build rather than a version
that shipped many times.

#### 3.5.1

📄 **The status footer counts what you have changed.** The TUI's location row
already told you which tree you were in — path and branch. It now also tells you
what you have done to it: `📄 3 · +128 -41`, files touched, then lines added in
bright green and lines deleted in bright red. Staged and unstaged work count
together, untracked files included, so a file you edited and then added shows up
once. A clean tree shows nothing.

#### 3.4.1

Opens the new beta channel on the same code as 3.4.0.

📦 **`/install-claude-plugin` fetches a Claude Code plugin and installs it.** Plank
already knew how to *load* a Claude Code plugin; now it can also grab one from
a GitHub repo, a `/tree/...` link copied straight out of the browser, a
marketplace, a `.tar.gz`, or a local directory. It sorts out the format
differences along the way — `${CLAUDE_PLUGIN_ROOT}` becomes a real path, and
nested hook config gets unwrapped — so the plugin's hooks and MCP servers just
work. Tried end to end with `obra/superpowers`: one command, all 14 skills
showed up on the next start.

### 3.4.0

Eleven features built on the DeepSeek-harness plan, and the theme is
self-knowledge: plank gets better at telling you what it is doing, remembering
what it has done, and staying inside its own guard rails while doing more.

🔍 **`plank --dump-config` tells you where every setting came from.** Settings
arrive from five layers — defaults, plugins, `~/.plank`, `./.plank`, CLI flags —
and "I set that and nothing happened" used to be a code-reading exercise. Now
each key prints with the layer that won and the layers it beat.

```
engine.ctx = 8192        <- CLI flag
                              (shadowed: ~/.plank/settings.json)
```

`/config --resolved` does the same inside a session, and additionally shows
which plugin won each contested skill or agent name.

🔁 **Loop guards.** The classic local-model failure is a loop: a stale edit
anchor sends the model into read/edit/read/edit and it does not notice. On the
third identical call it now sees *"you have called this tool with these
arguments 3 times; the result has not changed"*. Nothing is blocked — a
legitimate third read exists — and polling an async job is exempt, because a
poll looks exactly like a stuck loop. Separately, `tools.callTimeoutSec` gives
tool calls a budget and tells the model when one blew it, so a hung test suite
stops being invisible.

📄 **Big tool output is no longer a dead end.** Ask about a 5 MB build log and
`read` used to truncate with no way forward. Now the full payload goes to
`~/.plank/spill/`, the model gets a bounded preview plus a `continue_offset` it
can page with `more`, and `/export` still sees everything. The same applies to
oversized MCP results, which previously had no cap at all — one chatty server
could eat a whole context in a single call.

🧹 **Context gets reclaimed without a round-trip.** After a dozen large reads
their bodies are dead weight. Microcompact clears the old ones at end of turn,
keeping the newest three, anything small, and everything belonging to the task
you are on. It only runs when it would reclaim at least 4 KiB, because
rewriting the transcript invalidates the KV prefix and an eager pass costs more
than it saves.

🔎 **`/search` across your own history.** You remember fixing a Metal crash a
few weeks ago but not how. `/search metal` finds the session, shows the
snippet, and offers `/resume`. Crucially it is compaction-proof: long sessions
are both the ones worth searching and the ones that get compacted, so the index
keeps conversation the transcript has dropped.

🎯 **Goals survive the session.** `/goal --max 5 make the failing test pass`
runs an adjudicated loop you can walk away from. The objective is durable state
— it survives `/save`, `/resume` and `/compact`, so tomorrow you can still see
what it was pursuing and how far it got.

⭐ **`/rate` records what worked, where the model cannot see it.** A rating
lives in a sidecar, never the transcript, context or KV — if the model could
read your ratings it would optimise for them and the signal would be worthless.
`/insights` turns a week of them into satisfaction over time and the notes on
the worst turns.

🧰 **Three new tools, on by default.** `recall` lets the model search that same
session history instead of guessing or interrupting you. `fanout` runs several
independent subtasks and joins their reports in a fixed order, with optional
throwaway-worktree isolation for subtasks that edit. `run_code` batches a few
pre-decided operations into one turn instead of one round-trip each — and every
operation goes through the normal tool dispatch, so the sandbox, the `~/.plank`
grant and the `PreToolUse` hooks apply exactly as they would to a bare call.
Each can be switched off individually with `tools.recall`, `tools.fanout` or
`tools.runCode`.

🪵 **And a rule the rest of it rests on.** A test now asserts structurally that
everything reaching the model is reconstructible from the session log — either
a transcript entry or the separately-fingerprinted system prompt. Without it,
`/repro` and `/resume` are guesses.

### 3.2.0

The 3.1 beta line, promoted: the status bar learns to show what the model is
doing, the exit message learns to say where the session went, and — carried up
from the 3.0 betas — plank learns to read the screenshots you paste at it.

⏱️ **The exit summary reports where the time went, per model.** It used to print
a peak prefill rate and a peak generation rate — one lucky pass each, which
tells you nothing about the session you just had. Now every model that ran gets
a line: how long it spent prefilling and how long generating, each with the
session's average rate, and how long it spent running tools.

```
avg deepseek-v4-flash  prefill 12.3s (1420.5 tok/s)  ·  generation 45.2s (38.1 tok/s)  ·  tools 8.4s
```

That last figure is the one nobody was measuring. A turn that feels slow is
often not the model at all.

🧠 **The think segment shows the router working.** Two braille cells beside the
reasoning level re-roll on every decoded token, standing in for the mixture-of-
experts routing. Being straight about it: the real selection never leaves the
GPU on the Metal path, so plank derives the pattern from the token id. It is
honest about sparsity, about routing changing every token, and about the same
token lighting the same dots — and it does not know which experts. The reasoning
level itself is now colored by temperature, red for `max` down to grey for
`off`, so three columns are readable without reading the word.

📉 **The decode rate in the footer stopped lying on long prompts.** It was timed
from the start of the generation call, so it divided tokens by decode time plus
prefill plus the wait for the first token, and opened far below the real rate.
It is now measured from the first token out.

⚡ **Greedy chain decode on Metal.** At temperature 0 a run of argmax tokens is
decoded with the next token id kept on-device, dropping the per-token GPU sync
and logits readback. Output is bit-identical. It is off on M5, where it measures
slightly slower than the plain path — `PLANK_GREEDY_CHAIN=1` forces it on if you
want to re-measure on your own machine.

🔢 **The `--dspark` footer reads `1.5t/step`, not `1.5x`.** It was always tokens
committed per speculative step, and that is not a wall-clock speedup: on Metal
it sits above 1.0 on runs that decode *slower* than plain decode. Calling it a
multiplier was the bug.

And carried up from the 3.0 betas, which never got a stable entry of their own:
pasted screenshots stop being filenames.

👁️ **plank can finally read your screenshots.** Image pasting is on by default
now, and paired with the new [`ocr-mcp`](https://github.com/aovestdipaperino/ocr-mcp)
server the model can actually read what you paste. Screenshot a stack trace,
paste it, ask what it says. The transcription happens on your machine with a
0.9B OCR model: no cloud, no API key, no image leaving the laptop. Install it
with `brew install llama.cpp && cargo install ocr-mcp`, register it in
`.mcp.json`, and the guide walks through
[the weights](user-guide/09-extending.md#reading-images-with-ocr-mcp).

The feature had been compiled out behind `--features images` for a reason that
no longer holds. A pasted image reached the model as a path it had no way to
open, so the whole thing was a tease. Now there is a tool that opens it.

🖼️ **Pasted images are cached exactly as you pasted them.** plank used to
downsample every PNG to 2000px, a rule inherited from an image-upload API limit
that plank does not have and never did: the ds4 engine is text-only and never
uploads pixels anywhere. All the resampling did was throw away the pixel density
and the DPI metadata that an OCR tool then needs. The bytes now land in
`~/.plank/image-cache/` byte-for-byte identical to the source.

One consequence worth knowing: the cache is bounded by file count, not bytes, so
full-resolution captures make it larger than it used to be.

### 2.8.0

The 2.7 beta line, promoted: `/btw` learning to answer without stopping the
task, PDF reading, and an `/insights` report that stops overreaching — plus
shell escapes and compaction both learning a distinction they were missing.

🐚 **`!` and `!!` now differ by who sees the output.** A `!` command used to be
yours alone: it ran, you read the output, and the model never knew. That is now
`!!`. Plain `!` runs the command exactly the same way and then records it and its
result in the conversation, so `!cargo test` followed by "fix the failure" works
without you pasting anything. Neither form starts a turn, so `!` is not a way to
ask for something — it is a way to have already shown it.

🗜️ **`/compact` takes instructions.** `/compact keep the failing test cases
verbatim` steers that one summary. What you say is added to what plank already
asks for rather than replacing it, so the summary keeps its structure and gains
your emphasis. Automatic compaction asks exactly what it always did.

⏳ **Compaction says how far along it is.** It used to print one line and then go
quiet for as long as it took, which on a large conversation reads as a hang. The
throbber line now carries a flashing `compacting` with a bar and a percentage,
and the window title reads `🗑️ compacting...` until the pass ends.

🪝 **Compaction hooks fired for almost nobody.** `PreCompact` and `PostCompact`
ran only in the plain REPL, so if you use plank in a terminal — which is to say,
in the TUI — a compaction hook you had configured never ran at all. Both now
fire on both front-ends.

🛟 **A failed compaction no longer costs you the conversation.** If the model
came back with no usable summary, plank rebuilt the transcript anyway and put
that emptiness where the summary should have been. A pass with nothing to show
for it is now a failure: your conversation is left exactly as it was.

💬 **`/btw` answers beside the task instead of freezing it.** Asking a side
question mid-generation used to stop the main task dead until the answer was
done. The aside now runs on a fork of the session, interleaved with the main
generation, so the reply keeps streaming on the left while the answer fills the
panel on the right. The aside takes the larger share of the thread while it
runs, since it is the one you are waiting on.

One Metal command queue means this is time-slicing, not parallelism — nothing
finishes sooner overall. What changes is that the main task no longer stops.
Only one aside runs at a time, and questions are no longer queued behind one:
with the answer already on screen, holding the next one back bought nothing.

🧠 **The second `/btw` of a turn stopped rebuilding the whole conversation.** It
re-prefilled every token — around 14,600 of them on a moderate transcript, a
minute of dead air that read as a hang. A suspended turn generates twice into
one reply, but the cache index recorded the two halves separately while the
conversation holds them as one, so the next question no longer lined up with
what was cached and the engine started over. One reply is now one entry, and
the second aside reuses 99.9% of what it already had.

📄 **plank reads PDFs.** `read` on a `.pdf` gives you the document as Markdown
and pages through it like any other file — the same bounded chunks, the same
line numbers, `more` continuing where the last chunk stopped. Underneath it is
spatial text extraction over PDFium with OCR for pages that have no text layer,
so a scanned manual reads as well as a born-digital one, and the converted
Markdown is cached by content hash: paging through a 400-page document parses it
once. `visit_page` does the same for a PDF on the web, recognised by its URL or
by the bytes that come back, instead of handing you mojibake.

It is not a new tool and there is nothing to turn on. `read` simply stopped
finding documents unreadable — which took two goes to get right. The first
attempt worked perfectly and never ran, because nothing told the model PDFs were
readable, so it went looking for `pdftotext` instead; the prompt now says so in
one sentence. The second went looking, found the file, and refused it: the
16 MB cap on how much text a read may put in context was being applied to bytes
that never enter the context, so the 60 MB manual you actually wanted came back
as *too large to read*. Both fixed. Office formats are still a non-goal — the
converter reaches them by shelling out to LibreOffice, which plank is not going
to require behind your back.

🔍 **`/insights` tells you what it is doing, and stops.** The title reads
`introspecting...` while it runs, Esc and Ctrl-C actually take effect now
(the command runs inside the dispatch, so no key was ever being read), and a
stopped run leaves the report you already had whole rather than half-written.
It has also stopped drawing conclusions from numbers that are not there: a
history recorded before per-message timestamps sums to a near-zero hour count,
and the report used to read that back to you as "your total time spent is very
limited". Timing is now reported only when at least half your sessions carry it.

🟩 **Status lines read better.** `Opening page ...` and friends are the theme
green instead of dim pink, with any URL lifted to white so the target stands
out from the prose.

### 2.6.0

The 2.5 beta line, promoted: five betas' worth of the cache learning to keep
what it already knows, plus session branching, a handful of commands, and a lot
of progress-reporting that finally tells the truth.

⚡ **`/new` is fast again.** Starting a fresh session used to throw away the
system-prompt cache and rebuild it from scratch — thousands of tokens, twenty
seconds on a large prompt — while the progress bar sat at 100% claiming there
was nothing to do. It looked like a hang because, from the outside, it was
indistinguishable from one. `/new` now puts the cache back to exactly the state
a cold launch has, so the next turn only evaluates your question. On DeepSeek V4
Flash the same `write a haiku` → `/new` → `write a haiku` flow went from 31.7s
to 19.7s, and the token accounting dropped from a hidden 2509-token rebuild to a
7-token prefill. While the cache is being restored the prompt hides behind a
throbber, so you can see the brief pause instead of typing into a frozen line.

📊 **The prefill bar measures the work, not the prompt.** It used to run from
the cached prefix to the end of the prompt, so a warm turn that reused 8000
tokens and prefilled 200 opened at 97% and inched along, while the tok/s figure
beside it already counted only the new tokens. Bar and throughput now describe
the same 200 tokens.

🌳 **Sessions branch.** A conversation is a tree now, not a line. `/fork [n]`
starts a new branch from an earlier prompt of yours, `/clone` duplicates the
branch you are on, and `/tree` shows the shape and which branch is live.
Existing linear sessions load unchanged.

🧠 **The cache is layered.** What rarely changes (system prompt, then your
project's AGENTS.md/CLAUDE.md and local MCP tools) is checkpointed separately
from what changes every session (git status, the date). At launch plank restores
the deepest layer still valid and prefills only from the first thing that
actually differs — and the project layer is shared across every session in that
directory. Superseded snapshots are deleted instead of accumulating by the
hundreds of megabytes.

📤 **`/export [md|html]`** writes the transcript out as Markdown or a
self-contained HTML file.

📝 **Prompt templates.** Markdown files in `~/.plank/templates` or
`./.plank/templates` become `/name` commands, with `{{var}}` interpolation.
Built-in commands can never be shadowed.

⌨️ **A real prompt line.** Ctrl+G opens `$EDITOR` on what you have typed and
brings it back. Alt/Ctrl + arrows move by word, Alt/Ctrl + Backspace/Delete kill
by word, and the emacs bindings (Alt+B/F/D) work too. Long input wraps instead
of scrolling sideways.

🧑‍🔧 **Delegate to a sub-agent.** The model can hand a bounded task to a fresh,
scoped sub-agent with the `agent` tool and get back only its conclusion, instead
of filling the main transcript with the research. It runs as a sidechain off your
conversation and rolls back out afterward. An optional `name` picks one of your
`~/.plank/agents` personas.

📋 **Plan mode.** `EnterPlanMode` puts the model in a read-only phase — it can
research with read/list/glob/search but `write`, `edit`, and `bash` are refused
— until it proposes a plan with `ExitPlanMode` and you approve it. A cheap
course-correction before any edits land. Like the `task` and `agent` tools, it
is off by default: the DS4 model was not trained on it.

🔍 **File changes show as a git diff.** Edits render as a change card — an
`Update(path)` header, an added/removed summary, `@@` hunks in red and green —
and highlighting narrows to the changed words within a line rather than painting
the whole row. A brand-new file streams its contents dimmed as it is written.

🌐 **The web tools grew a browser.** `visit_page` fetches through an embedded
headless browser rather than curl, and `google_search` runs client-side. Web
access asks for consent first, with an "Always allow" option.

🔔 **Notifications and window title.** A turn that runs past 10 seconds ends with
a macOS banner headlined by your prompt; `ui.notifications` picks `always`,
`unfocused`, or `never`, and `/notify` toggles it live. The terminal title tracks
what plank is doing.

⚙️ **`/config`** is an interactive form over every setting (or
`/config ui.showThinking false` straight from the prompt), writing
`./.plank/settings.json` and applying immediately. `ui.showThinking: false`
hides the model's reasoning; `ui.reducedMotion` turns off every animation.

✨ **Animation and polish.** A shared 20 Hz clock drives the throbber, glimmer,
and flashes; thinking text is dim italic; tool dispatches flash in the status
bar; fenced code blocks are click-to-copy and drag-selection survives scrolling;
a CRT power-off animation plays on exit. The status bar shows context as a bare
percentage, with the live progress line pinned below the output.

🔌 **MCP over HTTP.** `.mcp.json` entries with a `"url"` (and optional
`"headers"`) connect over Streamable HTTP; stdio servers work exactly as before.

🆙 **Update checks.** A once-a-day, offline-safe peek at GitHub Releases hints
when a newer plank exists. Disable with `update.check`.

🧹 **Under the hood.** Saving and restoring the KV cache had grown three
implementations of the same file header, two payload layouts, and a legacy
fallback; it is now one type, one format, one owner. Two plank instances can no
longer interleave into the same cache file. Prefill runs in chunks so Ctrl-C
interrupts it promptly. The TUI no longer wedges at 100% CPU on a streaming code
block, providers retry transient HTTP failures with backoff instead of crashing
the run, and a task-list rewrite no longer invalidated the top of the prompt and
re-prefilled the whole conversation every turn. Your existing caches are rebuilt
once on first launch of this version; they are pure caches, so the cost is one
prefill.

The Homebrew formulas are `plank-agent` and `plank-agent-beta`.

### 2.0.2

The v2 line, promoted to stable. plank stays a local agent by default, but it
can now be driven remotely, serve one model to many sessions at once, and talk
to hosted models when you want them — plus a round of TUI polish.

📁 **The status bar tells you where you are.** The footer now leads with the
working directory (home shown as `~`) and, inside a git repo, the current
branch after a powerline glyph, both in the theme green — so a resumed session
in an unexpected folder or branch can't surprise you.

🔁 **Resumed sessions look like live ones.** `/resume`, `/switch`, and `plank
/resume` at startup now replay the conversation through the same renderer a live
turn uses: assistant replies come back as rendered markdown with thinking dimmed
and tool-call banners intact, instead of a flat wall of text.

📜 **Long output scrolls all the way.** Big reports like `/context` now scroll to
the very bottom instead of stopping a few lines short.

✨ **A livelier prefill.** While the prompt is being ingested, the footer now
animates with the same spinner and verb as token decoding, so you can tell it is
working rather than staring at a frozen bar.

🎛️ **Drive plank from anywhere.** A remote-control channel lets another process
or machine attach to a running instance over a loopback WebSocket: mirror its
output, send prompts and commands, and take or hand back control. `plank remote
<url>` is a terminal client, and a small web client is served straight from the
instance. Loopback only by default, token authenticated, with an Origin
allow-list for browsers.

🌐 **Remote and hosted models.** `plank serve` turns one machine into an
inference host over HTTP, and `--remote <url>` points a thin client at it, so
the heavy Metal box does the work while you drive from a laptop. Behind the same
engine boundary, `--provider openai` and `--provider anthropic` route turns to
hosted models, with native tool calls translated back into plank's own tool
syntax so tools behave the same either way. Anthropic prompt caching is on by
default.

🧩 **One model, many sessions.** A shared, reference-counted engine
(`--shared-engine`) loads the weights once and hands out independent sessions
over a single GPU, fairly time-sliced, each with its own context. Admission caps
(`--max-sessions` and a KV-memory budget) keep it from oversubscribing the
machine, and idle sessions can be snapshotted to disk and restored on demand.

⏸️ **Side questions that truly freeze the task.** A mid-generation `/btw` now
genuinely suspends the running reply, answers the aside, and resumes byte for
byte where it left off with zero re-prefill, instead of rewinding and re-running
the step. This is the default now; `--disable-btw-suspend` falls back to the old
boundary queue.

🔖 **Checkpoints and rollback.** `/checkpoint <name>` snapshots the whole
conversation, transcript and live KV together, and `/rollback <name>` returns to
it without leaving the session, so you can explore a risky direction and step
back cleanly. The KV restore means a rollback resumes with no re-prefill, and it
is itself undoable.

💾 **Instant resume.** Sessions now persist the engine KV alongside the
transcript, so `/switch` and `/resume` restore the warm cache instead of
re-reading the whole conversation, and `/strip` reclaims that disk when you do
not need it.

⌨️ **Live command highlighting.** As you type, a valid slash command lights up
green in the prompt and the `!` shell marker turns red, so you can see a command
is recognized before you press Enter.

📁 **`@` to reference a file.** Type `@` in the prompt for a fuzzy typeahead over
your repo's files, directories, and MCP resources. Tab extends the shared
prefix, Enter drills into a directory, paths with spaces get quoted, and your
project's own files sort above vendored submodule paths.

🔍 **The model can find files.** A `glob` tool lets it locate files by pattern
(`**/*_test.rs`) directly, instead of shelling out to `find` — and it reliably
reaches for it. Alongside it, plank now speaks the MCP *resource* protocol, so
the model can read content a server publishes as resources, not just call its
tools.

⚙️ **Settings file.** Preferences you would otherwise retype — model and backend
defaults, `@`-completion tuning, sandbox and `/btw` defaults, the MCP timeout —
live in `~/.plank/settings.json`, overlaid per project. A startup line names
anything in force, so a file that quietly picks the CPU backend can't hide as
"plank got slow."

🐚 **Better `!` shell commands.** Output now streams into the view as the command
runs instead of arriving all at once at the end, and arrow-key history on a `!`
line cycles through past shell commands only. History is also scoped to the
directory you are in, so one project's commands stay out of another's.

✅ **A task list that survives compaction.** The model keeps a structured,
visible task list as working memory: it shows as a counter in the status bar
and a short strip of the active and upcoming tasks, `/tasks` prints the whole
thing, and — the point — it persists through compaction, `/resume`, and
checkpoint rollback, so a long task's plan is not the first thing lost when the
window fills.

🧑‍🔧 **Named agents.** Define specialized subagents as markdown files in
`~/.plank/agents/`, list them with `/agent`, and dispatch one with `/subagent
<name> <task>`. Skills also became something the model can reach for on its own
mid-task, not just a command you type.

🪝 **More hooks.** Hooks now fire on prompt submission, session start and end,
before and after compaction, and on tool failure — several able to inject
context into the turn. A JSON response can halt a turn, warn without blocking,
or run a hook asynchronously, and matchers can key on a command's arguments
(`bash(git *)`).

All still local first, macOS, open source.

### 1.6.0

The whole 1.x line, promoted to stable. plank is a terminal coding agent
written in Rust that runs DeepSeek V4 Flash locally on Apple Silicon through
Metal. No cloud, no API bill, the model lives on your machine. It began as a
functionality by functionality port of a C reference agent, and the last
stable was 0.9.10. Here is what the road to 1.6.0 delivered.

⌨️ **Type while it thinks.** Every turn runs on a worker thread, so the prompt
stays live during generation. Write your next message, or fire off a quick
question, without waiting for the model to finish.

💬 **Side questions that do not derail.** The `/btw` command answers from the
shared conversation context while the main task keeps running. The screen
splits, the answer streams on the right, the work continues on the left, and
none of it touches the real transcript. It stays on screen until you dismiss
it.

🤖 **Delegation.** `/subagent` hands a task to a sidechain run of the same
model with full tool access, and only the final report comes back.

💾 **Remember and resume.** Sessions now get memorable names like
`deadly-einstein` instead of a hash, save automatically on exit, and reopen
with `plank /resume`. Persistent memory carries durable notes across sessions.

🧩 **Extend it.** Skills turn markdown files into slash commands, hooks wrap
your own scripts around tool calls, and an opt in sandbox fences the shell
commands the model runs.

🧠 **Context that lasts.** Layered compaction reclaims the window in escalating
steps and re-attaches your working files across the boundary, so long sessions
keep their footing.

🛟 **Reliability.** A single-instance guard turns the old "cannot load model"
crash into a clear message, and a green rule now separates the scrollback from
the resting prompt.

### 0.x — the foundation

The pre-1.0 line, where plank became a working local agent. It was ported from
the `ds4_agent` C reference functionality by functionality, each C section
becoming an idiomatic Rust module with its own tests, and the wire formats kept
byte for byte identical to what the model was trained on.

🧠 **Real local inference.** DeepSeek V4 Flash runs on Apple Silicon through
Metal, wired in over FFI and kept behind an `Engine` trait, with an echo stub
so the whole app still builds and runs without a model.

🖥️ **A full-screen terminal UI.** A Ratatui interface (with a plain line REPL
and a headless mode) renders assistant replies as markdown with syntax
highlighted code, mouse-wheel scrollback, and a live status bar showing tokens,
throughput, and context usage.

⬇️ **One-keypress model download.** With no model on disk, plank offers to fetch
the quantized GGUF from Hugging Face. The download is resumable, guarded by a
RAM check, and keeps you company with a live progress gauge.

⚡ **Fast startup.** The system prompt is prefilled once and snapshotted to a
fingerprinted checkpoint, so a fresh launch restores the warm KV cache instead
of recomputing it, and each turn reuses the cached prefix.

🧰 **A real tool suite.** File read and edit (with `[upto]` anchored
replacements), synchronous and background shell commands, and web search, all
framed exactly like the C reference, plus a strict DSML tool-call parser with
on-screen banners.

🔌 **MCP support.** Stdio MCP servers listed in `.mcp.json` are launched at
startup and their tools exposed to the model, with a `primaryTools` list to
keep the system prompt small.

💾 **Sessions and context management.** Conversations save, list, and switch;
context compaction reclaims the window with a durable summary plus a verbatim
tail; and upgrade-time cache maintenance clears exactly what a new version can
no longer trust.

🍺 **A Homebrew hotfix (0.9.10).** The last release of the line fixed installs
from the tap that could not load any model, because the Metal kernel sources
were resolved from a compile time CI path that did not exist on your machine.
The kernels now ship inside the bottles (`share/plank/metal`) and are resolved
at runtime, and the engine-open error says plainly when they are missing
instead of blaming the model file.

All local, macOS, open source.
