# ds4 plugin smoke test

**Result of the 2026-12-05 run (steps 1 to 9, DeepSeek V4.1 Flash Q2 with SSD
streaming, M5 Max 128 GiB, `PLANK_DS4_PLUGIN` explicit route): every step
passed.** Chat prefilled only the new turn (13 tokens on the second); the
hosted suite passed 4 of 4; plank answered and ran a tool through the plugin;
a second plank was refused with the plugin's lock message; the shell-escape,
bash-tool and `suspend_model` yields each ran with no ds4 plugin alive during
the command, a new plugin PID afterwards, `Restored` in `kv-debug.log`, no
`rebuilding` line, and the conversation intact; quitting freed the lock.
Qwen3.8 was run the same day (bare chat, hosted suite 4 of 4, plank with a
tool call; it refuses SSD streaming, which the core never enables for it).
The managed route ran too, with the CI-built `ds4-plugin-v0.1.0` downloaded
from its release (`model ready: DeepSeek V4.1 Flash (ds4 plugin)`). Its first
run failed to open the model because the bare installed plugin could not find
the Metal kernels; the core now passes `DS4_METAL_DIR`. Not covered: V4
(`dsml`) and vision. The text below was written before the run and is kept as the
procedure.

**Before the run, none of this had been run by the assistant that wrote it.** Every step
needs a real DeepSeek or Qwen checkpoint and the machine's model lock, which
the development sessions never take. The automated suites cover the routing,
the argument building, the fallback decision, the drop-and-reap of a plugin
process and the GPU-yield cycle over a scripted plugin, but these code paths
have never run against the real `ds4-plugin` binary and a real model:

- the real exec of `ds4-plugin` inside the GPU-yield reopen
  (`ds4_plugin_reopen` calling `start_plugin`);
- the skipped `acquire_model_lock`, with the plugin's own probe (exit 3)
  being the only lock check, and its stderr tail reaching the error;
- the order on the plugin route: model download, then companions and SSD
  streaming, then the finished `--tuning-json`;
- the in-process fallback after the core already prepared the open (managed
  route only), including its late lock probe;
- `suspend_model` on the plugin route;
- an undownloaded `ds41` or `qwen` on the managed route, which now reaches the
  plugin install and trust prompt before the model download (it ran
  in-process before the catalog `syntax` hint).

The managed route (`PLANK_ENGINE_PLUGINS=1`) cannot be checked yet: the
shipped `engines.json` lists no ds4 plugin until a release exists. Everything
below uses the explicit `PLANK_DS4_PLUGIN` route.

Run every step from the repository root, with the `refs/ds4` submodule
checked out, on an Apple silicon Mac with at least 96 GiB of RAM. Quit every
other plank first (Ctrl+D): one process per machine may hold the model.

1. Build the plugin and plank with the C engine.

       cargo build --release -p ds4-plugin
       cargo build --release

   Pass: `target/release/ds4-plugin` and `target/release/plank` exist.
   `target/release/ds4-plugin` with no arguments prints its usage line and
   exits 2. If it prints `ds4-plugin: built without the ds4 engine`, the
   submodule is missing or `PLANK_NO_DS4` is set.

2. Chat with the bare plugin (no plank involved). Use the GGUF of the engine
   you are checking, for example `~/.plank/ds41.gguf`.

       target/release/ds4-plugin ~/.plank/ds41.gguf --chat

   For a bare V4.1 checkpoint on a 128 GiB machine add SSD streaming, which
   plank decides by itself but the plugin leaves to its caller:

       target/release/ds4-plugin ~/.plank/ds41.gguf --chat --tuning-json '{"ssd_streaming":true}'

   Type a question at the `> ` prompt, then a follow-up, then `/quit`.
   Pass: a sensible reply streams to stdout and a stats line (tokens, tok/s,
   prefilled tokens, context in use) follows each turn on stderr; the second
   turn prefills only its new text. Fail: exit 1 with an open error, or exit
   3 with `another plank (ds4) instance is already running (PID n)` (quit
   that plank and retry).

3. Run the ignored hosted test: the conformance suite, a KV handle round
   trip, a clean shutdown and a respawn after a kill, over the real binary.

       PLANK_TEST_DS4_MODEL=~/.plank/ds41.gguf cargo test --release -p ds4-plugin --test hosted_ds4 -- --ignored --nocapture --test-threads=1

   Add `PLANK_TEST_DS4_SSD=1` for a bare V4.1 checkpoint on a 128 GiB
   machine. The test expects the `dsml41` dialect; for another checkpoint
   set `PLANK_TEST_DS4_SYNTAX=dsml` (DeepSeek V4) or `PLANK_TEST_DS4_SYNTAX=qwen`.
   Pass: `test result: ok. 4 passed`. Fail: any failed check is named in the
   conformance report printed with `--nocapture`.

4. Launch plank on the plugin. Point it at the engine you are checking and
   keep a KV debug log for the next steps.

       PLANK_DS4_PLUGIN=$PWD/target/release/ds4-plugin PLANK_KV_DEBUG=$PWD/kv-debug.log target/release/plank --model ds41

   Pass: stderr shows `plank: loading model <path> in <plugin> (log:
   ~/.plank/engine-host.log)...` and then `plank: model ready: <model name>
   (ds4 plugin)`; `pgrep -fl ds4-plugin` in another terminal shows one
   child. Ask a question and a follow-up; both answer, and a tool call (ask it
   to list the files here) runs. Fail: `ds4 plugin: ...` with the plugin's
   last log lines appended; read `~/.plank/engine-host.log`.

   While it runs, start a second `target/release/plank --model ds41` with the
   same variable in another terminal. Pass: it refuses with `another plank
   (ds4) instance is already running (PID n)` quoted from the plugin's log,
   and the first plank is unaffected.

5. GPU yield from a shell escape. In another terminal, in the directory
   plank was launched from, create a script that refuses the GPU once and
   then reports whether a ds4 plugin is still running:

       cat > gpu-once.sh <<'EOF'
       #!/bin/sh
       if [ ! -e .gpu-once.marker ]; then
         touch .gpu-once.marker
         echo "GPU not available: smoke test"
         exit 75
       fi
       rm -f .gpu-once.marker
       echo "got the GPU"
       pgrep -fl ds4-plugin
       echo "pgrep exit $?"
       EOF
       chmod +x gpu-once.sh

   In plank, type `!./gpu-once.sh`.
   Pass: the status line shows `plank: ./gpu-once.sh needs the GPU;
   unloading the model and running it again`, then the re-run prints `got the
   GPU` and `pgrep exit 1` with no process listed (no ds4 plugin was
   running, which is what freed Metal and the lock; an exit of 2 or more is a
   pgrep error, not a pass), and afterwards `pgrep -fl ds4-plugin` shows a new
   child with a different PID. Ask a follow-up about the earlier
   conversation: it answers without a long prefill. `kv-debug.log` has no
   `gpu yield: ...; rebuilding` line, and `ls "$TMPDIR"/plank-gpu-yield-*.kv`
   finds nothing. Fail: no notice at all, only `GPU not available: smoke
   test` with exit 75 (the route returned no reopen factory, so the cycle is
   disarmed; delete `.gpu-once.marker` before retrying), or `the model could not be reloaded after a command used
   the GPU (<error>); it will be retried at the next prompt` (read
   `~/.plank/gpu-yield.log` and `~/.plank/engine-host.log`; the next prompt
   should retry the load), or a `rebuilding` line in `kv-debug.log` (the KV
   did not come back by path and the conversation was re-prefilled).

6. GPU yield from the model's bash tool. Ask: "Run ./gpu-once.sh with the
   bash tool and tell me exactly what it printed."
   Pass: the same notice as step 5, and the model reports `got the GPU` and
   `pgrep exit 1`; the conversation continues on the reloaded
   plugin, with no `rebuilding` line added to `kv-debug.log`.

7. `suspend_model`. Ask: "Use the bash tool with suspend_model set to true to
   run `pgrep -fl ds4-plugin; echo "pgrep exit $?"`, and tell me what it
   printed."
   Pass: the status line shows `plank: suspending the model for this
   command`, the output is `pgrep exit 1` with no process listed, and the next reply comes from a fresh
   plugin (new PID) with no `rebuilding` line. Fail: the call result says
   `suspend_model ignored: no local model to release` (the route returned no
   reopen factory), or the model never sends the parameter (check that the
   system prompt carries the `suspend_model` note).

8. Quit plank with Ctrl+D.
   Pass: within 10 seconds `pgrep -fl ds4-plugin` shows nothing and
   `lsof /tmp/ds4.lock` shows no holder.

9. Clean up.

       rm -f gpu-once.sh .gpu-once.marker kv-debug.log

   Nothing else to undo: the variables were set on the command lines only.

A pass is every step passing. Report a failure with the step number, the
exact stderr or status line, and the tails of `~/.plank/engine-host.log` and
`~/.plank/gpu-yield.log`.
