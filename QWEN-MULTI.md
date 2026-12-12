# Qwen4 parallel sub-agents: work log

A log of how Qwen4 learned to run sub-agents in parallel, branch
`feat/qwen4-batch-fanout` (December 2026). The mechanics and the gotchas
are in `FINDINGS.md` ("Qwen4 sub-agent fan-out (batched slots)"); this file
records the order of the work, the measurements behind each decision, and
what was tried and dropped.

## Where it started

A prompt asking plank for sudoku generators in four languages "using
PARALLEL agents" showed one sub-agent at a time on `leanqwen` (Qwen4). Two
things kept it serial:

- Only an engine with a batched path could run sub-agents together, and
  Qwen4 had none: `agent` calls ran one after another, each as a sidechain
  on the live session.
- The batched path in the agent required every call to name a defined
  agent, so the common case (unnamed, general-purpose) never reached it on
  any engine.

The choice made was "interleaved, then batch": first give each sub-agent
its own GPU state (a *slot*), then decode all slots in one pass.

## What was built, in order

1. **Batched slots** (`d5225a5f`). `Graph::fork_slot` copies the live
   session's state into a slot (GDN states and conv histories, attention
   rows with their block keys, PLE history, positions, steering), and
   `Graph::forward_slots_greedy` decodes one token for every slot in one
   command buffer. Everything row-independent (projections, HC mixes, MoE,
   head) runs once over all rows; the GDN scan, PLE conv and attention core
   run per slot. Slots persist across rounds (two rollback marks, body then
   generation prefix), so later rounds prefill only the new turn. Unnamed
   `agent` calls became eligible.
2. **Memory bound and fallback** (`a6190991`). A fan-out may use a quarter
   of RAM (`FANOUT_RAM_DIVISOR`); over that, or when forking fails, it falls
   back to serial sub-agents. `agents.maxParallel` groups wider blocks. A
   real-model test covers the life cycle: the fork kept all 71 parent
   tokens, round two resumed both slots prefilling 18 tokens each, and the
   parent's next turn reused its 71.
3. **Throughput logging** (`e7844b8b`). The KV debug log
   (`PLANK_KV_DEBUG`) gets one line per fan-out with tokens, time, and a
   breakdown by batch width.
4. **Speculation on the last slot** (`2ad21cc7`). A slot decoding alone
   steps with its MTP head (draft one, verify two), as a lone generation
   would. Tokens are unchanged; `PLANK_QWEN4_FANOUT_MTP=0` turns it off.
5. **Unknown agent names** (`9dc06fc7`). The model invented names like
   `csharp-sudoku`; the batched path now runs them as the general-purpose
   sub-agent with a note, as the serial path did, instead of refusing the
   block.
6. **Step-driven fan-out** (`8d0977c6`). `Engine::fanout_begin`,
   `fanout_step`, `fanout_resume`, `fanout_end`: a slot whose reply ends is
   handed back at once, runs its tools, and rejoins the batch, instead of
   every slot waiting for the slowest each round.
7. **Profiling** (`b2eb40ba`). `metal_fanout_stage_profile` times a batched
   step with one stage left out at a time, all in one process.
8. **Tools in the background** (`16ec9864`). For the length of a fan-out
   the engine runs on a decoder thread; the agent's thread runs finished
   slots' tools (they need the whole agent) and sends their next prompts
   back. A `FanoutBusyEngine` holds the engine's place, answering its
   identity and refusing to generate.
9. **No copies around the attention core** (`b97a8ec7`). A slot's
   attention core reads and writes the driver's rows directly
   (`attn::core_io`).

10. **GPU yield inside a fan-out.** A sub-agent's command that asks for the
    GPU (exit 75 and the marker, or `suspend_model`) used to find only the
    stand-in engine and run without a cycle. Now the decoder hands the
    engine back, ending its fan-out; the cycle unloads, re-runs and
    reopens; and a new fan-out resumes every sub-agent still owed a reply.
    A reply that was mid-decode starts over rather than being committed
    half-finished.
11. **Fixture tests on the wrong file.** `the_q4k_file_binds` and the
    `*_matches_the_c` tests failed only because the fan-out tests had been
    run with `QWEN4_GGUF` pointing at LeanQwen, while every parity test in
    the crate reads that variable as the recorded Q4K checkpoint. The
    fan-out tests compare slots with each other and take any Qwen4 file,
    so they now read `QWEN4_ANY_GGUF` first.

## Measurements

Model LeanQwen Q4_K_M on an M5 Max. The benchmark prompt: sudoku generators
in 2, 4 or 8 languages, one sub-agent per language. Rates are the
sub-agents' combined decode tok/s; "gain" compares with the parent's own
single-stream decode (with MTP) in the same run.

| Languages | Lockstep rounds | + speculating last slot | + rejoin without waiting |
|---|---|---|---|
| 2 | 74 (0.81x) | 101 (0.92x) | 99 (1.35x) |
| 4 | 77 (0.93x) | 87 (1.03x) | 92 (1.36x) |
| 8 | 90 (1.23x) | 93 (1.24x) | 104 (1.44x) |

Isolated, on an idle and cool GPU (`metal_fanout_throughput`): one slot
11 ms per step, eight slots 37-39 ms at depth 4k and about 42 ms at 32k,
so 190-207 tok/s combined. Depth costs little.

Where an 8-slot step goes, at depth 4k (44 ms step):

| Stage | Time saved when left out |
|---|---|
| MoE | 16 ms |
| Per-slot attention core | 8 ms |
| HC mixes | 5.6 ms |
| Shared projections | 2.8 ms |
| Head | 1.9 ms |
| Per-slot GDN scan | 1.6 ms |
| Per-slot PLE conv | about 0 |

With tools in the background (8 languages), the fan-out decoded for 95% of
its length instead of 89%, and the time with nothing decoding fell from
61 s to 33 s.

## Lessons on measuring

- **The GPU's state moves timings by up to 50%.** After half an hour of
  sustained load (and with a Time Machine backup running) the same 8-slot
  step took 47-70 ms instead of 37-39. Warm up, take a median, compare
  configurations in one process, alternating.
- **End-to-end runs are not an A/B.** Sub-agents sample with temperature,
  so the same prompt produced 50k tokens in one run and 73k in the next,
  and one sub-agent sometimes runs alone for minutes. Per-width rates and
  the share of time spent decoding are meaningful; wall time is not.
- **Identical slots time the same as different ones.** The worry that
  forking every slot from one token flattered MoE (same experts for every
  row) did not hold: 43.5 against 44.7 ms.

## Tried and dropped

- **Batching attention across slots.** Depth turned out not to matter (4k
  to 32k adds about 4 ms to an 8-slot step). A build with no barriers at
  all in the slots' attention (wrong tokens, an upper bound) saved 3.5 of
  54 ms: the rest is each slot reading its own cache, which a fused kernel
  would read just the same. Only the copy removal (item 9) was kept.
- **A 32-row driver scratch** so the batched Q8_0 matrix kernel could run:
  no difference, the model's projections are Q4_K/Q6_K and do not take
  that path.
- **Running tools on another thread.** Tools need the whole agent
  (permissions, hooks, the `ask` panel, tasks), so the decoder moved
  instead.

## What is left

- MoE is the largest share of a batched step and is bound by reading
  expert weights; a different model or quantization would change it, not a
  kernel tweak.
- A sub-agent decoding alone leaves the GPU idle while it runs its tools.
  This is not fixable inside the fan-out: its next prompt is the tool's
  output, so there is nothing to decode until the tool ends, exactly as for
  a serial sub-agent.
- Replies that were mid-decode when a sub-agent's tool takes the GPU for a
  yield start over afterwards (see below).

## Knobs

- `PLANK_QWEN4_FANOUT=0`: sub-agents run serially.
- `PLANK_QWEN4_FANOUT_BATCH=0`: slots, but stepped one at a time.
- `PLANK_QWEN4_FANOUT_MTP=0`: no speculation on the last slot.
- `agents.maxParallel`: how many slots decode together.
- `PLANK_KV_DEBUG=<file>`: the fan-out and decode throughput lines.
- `QWEN4_ANY_GGUF`: the Qwen4 file the fan-out tests run on (any file;
  `QWEN4_GGUF` stays the recorded Q4K checkpoint the parity tests need).
