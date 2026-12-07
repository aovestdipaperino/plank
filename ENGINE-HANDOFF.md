# ENGINE-HANDOFF

Handoff for the engine work on branch `d4-rust` of `/Users/enzo/Code/plank`, written 2026-12-06 after every background task was stopped on request. Read this top to bottom before touching anything. Where this file and a plan or spec disagree, the plan wins for task detail and this file wins for state and decisions.

## 0. One-paragraph summary

The goal began as "port the DS4 (DeepSeek V4.1) engine to Rust so plank no longer needs the C FFI". That was done (pure-Rust V4.1 engine on CPU and Metal, then the whole C engine deleted). The user then changed direction: **remove the DeepSeek engine and all DeepSeek support, remove the older Qwen versions (Qwen3.x / Qwen3.8-Flash-Next), and implement Qwen4 (`qwen4exp`, Qwen4-35B-A3B) as a native `NativeEngine<F>` family, fast, with directional steering, `qwen4fast` (the Q4K file) as the default engine for all profiles.** Qwen4 milestones M1 and M2 are finished and committed, M3 is 7 of 8 tasks committed with task 8 half done in the working tree, M4 to M8 are not started. Nothing is pushed or merged.

A `/goal complete` Stop hook was active in the session: it nags whenever work looks unfinished. It is satisfied only when the whole goal (Qwen4 running in plank as the default, DeepSeek and Qwen3 removed, steering working) is done and verified.

## 1. What the user asked for, in order (authoritative requirements)

1. Port DS4 to Rust on branch `d4-rust` (done; scope was everything except CUDA/ROCm).
2. "remove C path and remaining code", "all C code, like parity tests, etc" (done in commits `5e78aebd` and `c58e2147`; submodule `refs/ds4`, FFI, harness tools, c_parity tests, libds4core build all gone).
3. "add qwen4 to d4-rust, remove older qwen versions."
4. "actually remove ds4engine and implement qwen4 as nativeengine family". When asked which engine, the user answered: **"Remove Ds4RustEngine with support for DeepSeek variants. Implement qwen4 as a native one and make it fast."** So `src/ds4rustengine.rs` and every DeepSeek variant go, and performance is a hard requirement.
5. "move the deepseek model files to SD card if it fits" then "delete the model": **done**. `~/.plank/models/DeepSeek-V4.1-Flash-Q2.gguf` (365.7 GB) and the symlinks `ds41.gguf`, `ds41.vision.gguf`, `ds4flash-unc.gguf`, `ds4flash-unc.mtp.gguf` were deleted. DeepSeek model-gated tests now skip.
6. "use qwen4fast (Q4) as default for all profiles."
7. "don't forget to support steering in qwen4" (new milestone M8 below; M9 had just deleted the old steering plumbing).
8. "stop everything, all background tasks and generate a very detailed at sub-sub-task level handoff in ENGINE-HANDOFF.md" (this file).
9. Standing preferences: commit trailers on every commit (see 4.2); never push; never `git add -A`; `quicksort.py` stays untracked; no C code in the repo (oracle C lives outside it); no em-dashes in prose written for the user; `docs/superpowers/` and `.superpowers/` are untracked on purpose (specs and ledgers are not committed).

## 2. Repository state at handoff

Branch `d4-rust`, HEAD `51cf4c9a`. Not pushed. `main` untouched.

Working tree (uncommitted, all part of **M3 Task 8**, see 6.2):
- `FINDINGS.md` (+68 lines): a new section "Qwen4 session (milestone 3): f16 cache, checkpoints, replay and snapshots". It still contains the literal placeholder text `LONG_DRIFT` that must be replaced with the measured long-case drift numbers.
- `crates/ds4-engine/src/qwen4/forward.rs` (doc comment only), `crates/ds4-engine/src/qwen4/mod.rs` (module doc for M3).
- `crates/ds4-engine/tests/qwen4_session_parity.rs` (+138 lines): the ignored long tests, not yet run to completion. The agent was waiting on the result of an ignored-test run (background job id `bk58anqce`) when it was stopped. Its result is lost. Re-run it.
- `quicksort.py` untracked (not ours; leave it).
- `docs/ENGINES.md` is committed (`a57bf225`). It describes the engine layer and still says Ds4RustEngine exists (stale after M6).

No background tasks, agents or shells should be running. Verify with `pgrep -fl cargo` and `ListAgents` before starting.

### 2.1 Commit ledger on `d4-rust` since the DS4 port (oldest first)

DeepSeek default and C removal (milestone "M8" of the original DS4 port, now history):
- `20fd9de4` Rust engine is the default DeepSeek path
- `323ea7d7` Metal kernels vendored into `crates/ds4-engine/metal/` (last commit that still has the C and the submodule)
- `5e78aebd` refactor!: delete the C engine and everything serving it (recovery: `git revert 5e78aebd`)
- `c58e2147`, `cf7f6c26` docs
- `dae1a0af`, `27faa49d`, `773c0d48`, `3e6fbab7`, `d352e60f` (M9): dead C-only flags removed, `--shared-engine` and `src/host.rs`/`src/slice.rs` removed, **directional steering removed** (`773c0d48`), docs
- `a57bf225` docs/ENGINES.md

Qwen4 M1 (tokenizer, config, chat), report `.superpowers/sdd/qwen4-m1-report.md`:
- `6908323f` fixtures from the C, `bd8290b5` `qwen4::Config`, `4c320613` pre-tokenizer and `Vocab`, `00156e99` C chat builders, `927f8e10` template chat framing (`ChatFormat::Template`), `efdbad82` FINDINGS

Qwen4 M2 (CPU forward, bit-exact vs strict-FP C on macOS), reports `qwen4-m2-a/b/c-report.md`:
- Task 1 `f060852b`, 2 `5d3c1a9c`, 3 `fb4d87d4`, 4 `a5fa91f8`, 5 `78ceb987`
- Task 6 `6503b6cc`, 7 `a47f3f27`, 8 `288a262f`, 9 `b85c26a3`, 10 `844030e9`, 11 `e39e9ff9`
- Task 12 `9e879fc4`, extra `94eebc94` (record 512th QSA score), Task 14 `d9002a8c` (committed before 13 on purpose), Task 13 `a67f8f09`, Task 15 `0e45e85a`

Qwen4 M3 (session), no report file yet (the agent died before writing `.superpowers/sdd/qwen4-m3-report.md`):
- Task 1 `21503fda`, 2 `128cf938`, 3 `aa78b039`, 4 `c982a6e3`, 5 `505776f2`, 6 `a4876482`, 7 `51cf4c9a`
- Task 8: **not committed**

### 2.2 Measured results so far

- Qwen4 CPU forward (Q4K file, 18 threads): 0.191 to 0.200 s/token (about 5 tok/s), 1 thread 1.90 s, strict C 2.04 s. Logits identical at 1 and 18 threads. Long 2,200-token case passes (199/199 logit rows, 280/280 stream rows, worst diff 0), 493 s wall.
- Resident weights 19.54 GiB (Q4K), about 35 GiB (Q8). Bandwidth ceiling on this M5 Max is about 149 tok/s decode for Q4K (spec 4.2).
- f16 KV session vs strict C: one attention step within `5e-3 * max(1, max|c|)`, worst 0.070 of the bound; whole-case worst top-64 logit diff 1.81e-1 chat (53 positions), 2.34e-3 eos, 1.17e-3 code, 3.06e-3 edges; argmax equals the C wherever the C's top-1 leads top-2 by more than 0.05.
- Checkpoint cost: 66,158,604 bytes (63.1 MiB) of recurrent state on the CPU; at most 8 retained.

## 3. Documents (all in the repo directory, untracked unless noted)

- Spec: `docs/superpowers/specs/2026-12-06-qwen4-rust-design.md` (architecture, performance targets, milestone table, M5 and M6 detail including the full removal list).
- Plans: `docs/superpowers/plans/2026-12-06-qwen4-rust-m1.md`, `-m2.md`, `-m3.md`, `-m4a.md` (9 tasks), `-m4b.md` (7 tasks). **No plans exist for M5, M6, M7, M8**; they must be written (see sections 7 to 10). Older DS4 plans and spec are in the same folders (`2026-12-06-ds4-rust-*`) and are history now.
- Ledger: `.superpowers/sdd/progress.md` (appended with the steering requirement); reports `.superpowers/sdd/m8-report.md`, `m9-report.md`, `qwen4-m1-report.md`, `qwen4-m2-{a,b,c}-report.md`.
- Committed: `FINDINGS.md` (quirk catalog; check it before re-deriving anything), `docs/ENGINES.md`, `CLAUDE.md` (stale about the default engine and Inkling engine names; M6 rewrites it).
- Memory dir `/Users/enzo/.claude/projects/-Users-enzo-Code-plank/memory/` holds only unrelated notes; nothing about this work is saved there.

## 4. Environment, conventions and gates

### 4.1 Oracle (the C) and how it is used now

The C engine is gone from the repo. The oracle is **outside the repo**:
- Source clone `/Users/enzo/Code/plank-ds4-upstream-merge/refs/ds4`, commit `68ba9aa5`. **That commit exists only in local clones** (not on GitHub). Push it to a fork or the whole oracle is unrecoverable. The clone's checkout is at `75ab1aa`, so builds use a `git archive 68ba9aa5` export.
- CPU oracle export: `~/.cache/plank-qwen4-oracle/ds4-68ba9aa5-strict`, built with strict FP (`-O2 -ffp-contract=off`, no fast-math), using the C's `--cpu --first-token-test` path (the C refuses real Qwen4 CPU inference otherwise).
- Harness sources and scripts: `~/.plank/oracle/qwen4/` (`harness.c`, `harness.sh`, `recorder.c`, `gen.sh`, `ft.sh`, `reduce.py`, `render_template.py`, `gen_unicode.py`, `README.md`). Editor diagnostics about unresolved includes in these files are harmless.
- **M4a needs a third export** `ds4-68ba9aa5-metal` (Metal objects must not mix with the CPU builds). Not built yet.
- Only the generated **fixtures** are committed (`crates/ds4-engine/tests/fixtures/qwen4/*`). They cannot be regenerated from the repo; FINDINGS says so.

### 4.2 Commit and process rules

- Trailers on every commit (agents used Opus; the controller's own commits used Sonnet):
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` (or `Claude Sonnet 5.5`) and `Claude-Session: https://claude.ai/code/session_01EpAxaQXanbuWKaSLrXkzUD`.
- Never `git add -A`; stage named files. Never push. Never commit anything under `.superpowers/` or `docs/superpowers/`.
- Workspace lints: clippy pedantic + perf with `-D warnings`; no `#[allow]` (use `#[expect(lint, reason = "...")]` only if unavoidable); `unsafe` only inside a Metal module; `ds4-engine` is std-only (no new runtime dependencies, so no rayon; the worker pool is std threads).
- Never loosen a tolerance or a fixture to make a test pass: diagnose against the C (or the CPU path for Metal). Numeric policy: pure IEEE kernels bit-exact to the strict C on macOS; libm-dependent code bit-exact on macOS and within 1e-6 relative elsewhere (the off-macOS class has never run on another platform).
- Method that worked: controller writes or commissions a plan per milestone, dispatches one subagent per batch of tasks with a brief pointing at the plan, the reports of earlier batches and the rules above, then reads the report and the git log. Agents must write their report to `.superpowers/sdd/qwen4-<milestone>-report.md` and return only status, commit hashes, a one-line test summary and concerns. Do not run two agents on the same files at once.

### 4.3 Gates and known failures

- Default engine-crate gate: `cargo fmt -p ds4-engine && cargo clippy -p ds4-engine --all-targets -- -D warnings && cargo test -p ds4-engine` (about 2.3 to 2.6 minutes, near the plan's 3-minute budget; M3 Task 8 must check it grew by at most 40 s).
- Workspace gate: `cargo clippy --workspace --all-targets -- -D warnings`. It fails to compile `crates/inkling-fast-engine/examples/fanout_bench.rs` (missing `fork_slots`, `prefill_slot`, `step_batch`, `drop_slots` on `Inkling2Engine`; from wip commit `fa26f9b8`, not our work). Use `--exclude inkling-fast-engine` or fix it. Before M6 declares the workspace green, fix or delete that example.
- Known failing tests unrelated to this work: 10 lib tests (`inklingengine` x5, `ui` memory-span x5); 5 bin tests in `main.rs` and `tests/qwen_manifest_adopt.rs` (fail already at `20fd9de4~1`, fallout of catalog commit `eda4da04`); rare flakes (singleton lock, pre-goal session, slash templates): rerun alone before blaming a diff. `cargo clippy -p plank --no-default-features` has 3 `unused_self` errors in `ui.rs` (pre-existing).
- `cargo test --lib` last measured: 3619 passed, 10 failed (the known ones). Plank's bin tests and root `tests/*.rs` were not rerun after the Qwen4 commits (only `crates/ds4-engine` changed, so low risk).
- Metal parallel-test hazard: `cargo test -p ds4-engine --features metal` stalled 63 minutes once in `metal_prefill` with three real-model tests in parallel (cause unknown; memory pressure suspected). Run Metal suites with `--test-threads=1`.
- Live runs cannot share the GPU or the model lock with a running user plank; use standalone cargo tests and `plank --ui console -m <path> -p "..."`.

### 4.4 Models on this machine

- `~/.plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf` (63,017,779,200 bytes, sha256 `08c681c782ed49766a8963d2d910ce25e9302cc6461e15d44aeb0852f232c81b`) and `...-Q8_0.gguf` (79,526,559,744 bytes, sha256 `75e3cd8f3fca448378ab464ba89344fc7be3a983318f9c26b16fc39fdf6a7a7e`), each with a `.gguf.json` sidecar.
- Tensor types: Q4K file = F32 336, F16 250, BF16 23, Q8_0 322, Q4_K 123 (experts only); Q8 file = 445 Q8_0. No Q6_K anywhere.
- `~/.plank/engines.local.json` already has a local `qwen4` entry for the Q8 file (with the old `"syntax": "qwen"` key, to be given `"family": "qwen4"` in M6).
- `~/.plank/qwen.gguf` and `qwen.vision.gguf` are dangling symlinks to the removed Qwen3.8-Flash-Next (target missing). `~/.plank/flint.gguf`, `inkling2-fast*.gguf` exist.
- The 38 GiB BF16 n-gram PLE table inside the Qwen4 file is read by positioned reads, never loaded.
- SD card `SD512` (95 GiB free) is too small for large models; irrelevant now.

## 5. Model facts (so a fresh agent does not have to rediscover them)

Qwen4-35B-A3B, arch `qwen4exp`: 40 trunk layers plus an MTP block (MTP deferred to M7); Gated DeltaNet on 30 layers and gated GQA attention with a QSA block indexer on every 4th layer; 4-stream hyper-connections; MoE with 256 experts (8 used) plus a shared expert; hashed n-gram PLE; partial NeoX M-RoPE (the C's reference rotates by `p3[i % 3]` and does not use `rope.dimension_sections`; `qwen4_rope_configure` is passed `context_length` 1048576, not 262144); KV bytes per token 26,240 (f16); window 262K. Full detail in the spec sections "The model" and "One token through the graph".

## 6. Remaining work in order, at sub-sub-task level

Order from the spec: M3 finish, M4a, M4b, M5, M8 (steering, user-added), M6, M7. (Spec says M6 after M5 and M7 after M6; the user added steering, which the spec had as out, so it slots after M5 and before M6 so M6's removal list can keep or drop the steering code consistently.)

### 6.1 Before anything else (10 minutes)

1. `git status`, confirm HEAD `51cf4c9a`, confirm the four modified files in section 2.
2. `pgrep -fl "cargo|rustc"` and `ListAgents`: no strays.
3. Decide whether to keep or discard the uncommitted M3 Task 8 work. Recommended: keep and finish (below), it is coherent.

### 6.2 M3 Task 8: long cases, budget, findings (plan `...-m3.md` lines ~400 to 416)

Sub-tasks:
1. Ignored long tests in `crates/ds4-engine/tests/qwen4_session_parity.rs` (diff exists): read what was written; confirm each has `#[ignore = "..."]` with its exact command in the reason, and that the default gate does not run them.
2. Run the ignored tests: `cargo test -p ds4-engine --release --test qwen4_session_parity -- --ignored --nocapture --test-threads=1`. Record the long-case drift numbers and wall times.
3. Replace the `LONG_DRIFT` placeholder in the new `FINDINGS.md` section with those numbers. Check the rest of that section against the plan's step 3 list (checkpoint cost and retention, replay cost, f16 cache drift, `truncates_exactly` reading, `PLANK_QWEN4_EXACT=0`).
4. Budget: time the default gate (`time cargo test -p ds4-engine`, idle machine) and compare with the pre-M3 figure (2.3 to 2.6 min). If M3 added more than 40 s, move the slowest model-gated M3 test behind `#[ignore]` and say so in FINDINGS.
5. `cargo clippy --workspace --all-targets --exclude inkling-fast-engine -- -D warnings`, then the full ds4-engine gate.
6. Commit `docs(findings): Qwen4 session checkpoints, f16 cache drift and replay costs` (stage `FINDINGS.md`, the test file, and the two doc-comment edits; check whether the `forward.rs`/`mod.rs` doc edits belong in this commit or Task 7's).
7. Write `.superpowers/sdd/qwen4-m3-report.md` and append "M3: complete (...)" to the ledger.

Also confirm M3's contract notes that M4 and M5 depend on: `Stepper` trait seam in `src/qwen4/session.rs` (CPU backend `CpuStepper`), `Session` span log with checkpoints every 512 tokens (default; max 8, thinned geometrically), exact truncation by restore plus replay (`truncates_exactly` reads as "does not rebuild from zero"; after a restore, truncating below the restored depth replays from zero), failure undo, snapshot in the C payload layout plus a plank trailer (`payload.rs`), `NativeSession` mapping table documented in Task 7's commit.

### 6.3 M4a: Metal decode (plan `...-m4a.md`, 9 tasks)

Preconditions: M3 done. Build the third oracle export first (Task 1 step 1). Add to every brief the user's steering constraints: the steering variant must enter the session KV key and snapshot signature, and the Metal graph needs a hook point after attention and FFN outputs.

- Task 1 (S0a) C Metal oracle and baseline: (1) build export `ds4-68ba9aa5-metal` with Metal on; (2) `metal.sh decode`: for each M2 short case (`chat`, `eos`, `code`, `edges` on Q4K; `chat` on Q8) write `DS4_QWEN4_FT_LIST` lines `"<id0>|<id1..idN-1>"`; (3) `reduce_metal.py` (stdlib only, `python3 -I`) writes `metal_c.json`; (4) `bench_c.sh` baseline on the concatenated long-context story and security prompts (at least 33,000 tokens), medians of `gen_steady_tps` at 2K and 32K and prefill rates; (4b) GPU-busy check before every C run (`ioreg ... Device Utilization %` at most 5, else retry 6 times at 10 s, then abort); (5) commit `test(ds4-engine): Qwen4 C Metal decode dumps and baseline` with only `metal_c.json`.
- Task 2 (S0b) bench harness, bandwidth probe, Qwen stage profile: `profile.rs` level parsing (unset 0, 1, 2, 3, garbage 0) and line format; `tests/qwen4_metal_ops.rs` `flush_keeps_queue_order`; `cargo run -p ds4-engine --release --features metal --example qwen4_metal_bench -- --probe` and record GB/s and ceilings at 2K and 32K (spec prior 535.4 GB/s); bench refuses to record when the GPU is busy and writes a ledger; stage timing behind `PLANK_QWEN4_TIMING`; commit.
- Task 3 (S1a) resident weights and dense matvecs: arg structs in `args.rs` with size asserts; port `mul_mv_ext` dispatch helpers (`ds4_gpu_mv_ext_nsg`, `_nxpsg`, `_r1ptg`, `_name`) privately in `dense.rs`; all 256 experts resident (loading refuses if they do not fit); tests vs the CPU per kernel with the C's own tolerances (cite source lines); commit.
- Task 4 (S1b) hyper-connections and PLE on Metal.
- Task 5 (S2) Gated DeltaNet on Metal, fused and unfused fronts; tests over every M2 `gdn` case (layers 0 and 38, zero and seeded state, x scales 1 and 8, Q8 case, three consecutive steps).
- Task 6 (S3) attention with QSA on Metal; positions 0, 5, 2050, 2051, 2054 plus 4095 and 8191.
- Task 7 (S4) MoE (Q4_K and Q8_0, all experts resident) and GPU argmax; T=1 and T=2.
- Task 8 (S5a) one-encoder decode graph end to end: `tests/qwen4_metal_logits.rs` vs the C Metal dumps and the CPU; on failure add a test-only `Graph::forward_streams` and find the first layer outside tolerance before changing anything; wire `--decode` in the bench (untimed one-token prefill until M4b exists).
- Task 9 (S5b) `MetalStepper` so the M3 session runs on the GPU: `tests/qwen4_metal_session.rs` with `SessionConfig { ctx: 256, checkpoint_every: 8, checkpoints: 3 }`; FINDINGS entries; workspace clippy and full gate; commit.
- Note: on Metal the kernels change with span length, so bit-identity holds only against the same span list cut at n; a different split must only stay within the end-to-end bound. Checkpoint spacing on Metal is one prefill chunk, not 512 (open decision: default chunk 512/2048/4096/8192 decided in M4b Task 5).

### 6.4 M4b: batched prefill and performance (plan `...-m4b.md`, 7 tasks)

- Task 1 Metal 4 tensor API as a `Context` option (`_nax` kernels, auto on M5 like the C). If Rust cannot compile them, rerun the C baseline with `DS4_METAL_DISABLE_METAL4=1` and record it.
- Task 2 (S6a) batched dense GEMMs and the hc GEMM path; `gemv_matches_the_cpu_at_every_threshold` for T in {1,2,3,4,5,8,9,16,17,32,33,64,65,128,192,200}, T=2048 ignored. Confirm the F16 kernel choice at T=4 and the selection table cell by cell against the C before coding.
- Task 3 (S6b) GDN prefill scan and chunked QSA attention.
- Task 4 (S6c) tiled expert GEMMs over token lists (`moe_chunk_matches_the_cpu`, T in {8,9,64,65}; 2048 ignored).
- Task 5 (S6d) prefill graph, chunked sessions and the chunk size: record C prefill dumps (`metal.sh prefill`, four Q4K short cases, Q8 `chat`, the 2,200-token case); tests vs the C and the CPU; choose chunk by benching 512/2048/4096/8192 (5 runs each) including worst-case truncate replay time (target under 1 s; a chunk above 512 breaks the spec's replay bound and must be recorded as a deviation).
- Task 6 (S7a) decode scheduling to the gates: measure first with `PLANK_QWEN4_TIMING=1`, tune one candidate at a time with a ledger line per run, gate at least 60% of the measured bandwidth ceiling and at least 95% of the C `gen_steady_tps` (2K and 32K). If missed after tuning, STOP and report to the user with medians and the stage split. The decode target in the spec is at least 90 tok/s.
- Task 7 (S7b) prefill to the gates and the Q8 gate: prefill 2048 and 8192 at least 95% of the C; one final interleaved session (median of 5, C and Rust interleaved, idle GPU, same token ids, MTP off, chunk pinned, Rust measured through the session); FINDINGS; workspace clippy; commit `perf(ds4-engine): Qwen4 Metal prefill to the gates; M4 findings`.

### 6.5 M5: plank integration (no plan yet; spec section "Integration in plank (M5)")

Write `...-m5.md` first (planner agent), then execute. Sub-tasks:
1. `src/qwen4engine.rs` with `Qwen4Family: NativeFamily` and a `Qwen4Session: NativeSession` over M3's session (Metal stepper on macOS, CPU elsewhere; `PLANK_QWEN4_CPU=1` to force CPU, analogous to the old `PLANK_DS4_RUST_CPU`). Implement `open`, `probe` (context length and `kv_bytes_per_token` 26,240 from the header alone), `session`, `truncates_exactly` (true, `PLANK_QWEN4_EXACT=0` makes it false), `Translator` (Qwen tool-call stanzas via `crates/trace-stream/src/qwen.rs`).
2. Cargo feature `qwen4` in the root `Cargo.toml` (default on), `src/lib.rs` declaration.
3. `src/main.rs` `route_native_with`: route `ModelFamily::Qwen` and catalog hint `"family": "qwen4"` to `NativeEngine::<Qwen4Family>`; stop `route_ds4_rust` refusing Qwen. `src/gguf.rs`: `qwen4exp` classification (already `ModelFamily::Qwen`).
4. `src/enginefit.rs`: `"qwen4"` hint runnable when resident weights (file size minus the 38.15 GiB n-gram table, or a catalog field) plus KV at the 8K window fit 80% of RAM; menu rows.
5. Chat format decision: A/B `ChatFormat::C` vs `ChatFormat::Template` on real turns (default stays C until the A/B). M1 hazards to resolve: the template splits at the first `</think>` and mis-splits replies that mention the tag without a leading `<think>`; trimming past assistant turns can make the re-rendered turn differ from the KV cache tokens (prefix reuse misses); `chat_begin` takes no think mode so callers must pair `begin_tokens` with `append_think_prefix`.
6. Reuse `src/sysprompt.rs` Qwen tools prompt unchanged; `.qwn.kv` transcripts and family tag 1 already exist.
7. Tests: `cargo test --lib`, `tests/wire_parity.rs`, a live headless run with a tool call on both files by path (`plank --ui console -m ~/.plank/models/qwen4/...Q4K.gguf -p "..."`), the `/engines` menu. Gate speed: decode through the whole stack at least 90 tok/s on Q4K if M4b reached it.

### 6.6 M8: steering in Qwen4 (user-added; no plan yet)

Write `...-m8-steering.md` first. Background: the C applied directional steering through `qwen4_graph_load_steering` (it printed "ds4: Qwen3.8 directional steering enabled:"); commit `773c0d48` removed plank's plumbing; `crates/plank-lib` kept `vectors::VectorStore` (`~/.plank/models/vectors.json`, 2.5 MB exists), `parse_steering` and profile `Steering` manifests. The KV fingerprint still has an empty variant slot, so existing checkpoint keys stay valid.
Sub-tasks:
1. Read the C steering implementation in the oracle clone (`ds4.c`, `dir-steering/`) and write down exactly where in the layer the vector is added (post-attention and/or post-FFN scale `ffn`/`attn`, per-layer vector shapes, which layers).
2. Engine side, CPU: a steering config in `qwen4::Forward` (vectors per layer, `attn` and `ffn` scales), bit-exact fixture vs the C (record from the strict C with a steering file), session snapshot signature includes the variant, replay and checkpoints include it.
3. Engine side, Metal: apply on the GPU through the hook point M4a left after attention and FFN outputs; parity vs the CPU.
4. plank side: restore from history (`git show 773c0d48`) the `--dir-steering*` flags, `/steer` in both front ends (TUI and plain), `Engine` steering methods and `kv_variant` (fill the empty fingerprint slot), `src/steervec.rs` (thin wrapper over plank-lib), profile steering resolution (`apply_profile_steering`, `resolve_steering`), the footer steering segment, the `/steer` restart switch in `profileedit`, the engines.local.json `steering` block. Restore only what the Qwen4 engine can honour; gate on a new `Engine::supports_steering`.
5. HAL profile (`aovestdipaperino/plank-profiles`, separate repo) keeps its `steering` block; the spec's plan to drop it is reversed. Do not edit that repo without asking.
6. Tests: steering on and off through `NativeEngine`, KV key differs by variant, restore refuses a mismatched variant. FINDINGS entry.

### 6.7 M6: catalog default and removal (spec sections "M6"; write `...-m6.md`)

Lands only after M5's live headless run passes. Order inside M6: default switch first, removal second.
Part A, default (needs a decision, see section 8.3):
1. `engines.json`: entries `qwen4fast` (default, Q4K, `"family": "qwen4"`, `"kvBytesPerToken": 26240`, bytes and sha256 from the table in 4.4) and `qwen4` (Q8_0), `"default": "qwen4fast"`, `"version": 3`. **No download URL exists**; the published layer needs one and refuses a local `path`. Until the user supplies a hosting URL, do not ship these entries or change the shipped default: set it on this machine only in `~/.plank/engines.local.json` (`"default": "qwen4fast"` plus a `qwen4fast` entry with `"family": "qwen4"` and `"main": {"path": "~/.plank/models/qwen4/Qwen4-35B-A3B-qwen4exp-Q4K.gguf"}`, and give the existing local `qwen4` entry `"family": "qwen4"`).
2. Tests in `src/engines.rs` (known-engine lists, `default_name`, `the_shipped_catalog_has_no_deepseek_or_qwen3_engines` extended), `src/testdata/engines-fixture.json`, `src/enginefit.rs` menu rows, `src/enginepick.rs` tests, `src/config.rs` help text.
3. Profiles: `examples/profiles/chatbgt/.plank-plugin/plugin.json` and `tests/fixtures/profiles/chatbgt/plugin.json` get `"recommendedModel": "qwen4fast"`; switch sample names in `src/profile.rs`, `src/profileedit.rs`, `src/dump.rs`, `crates/plank-lib/src/profiles.rs` where they stand for the default engine.
4. Docs naming the default: `README.md`, `docs/ARCHITECTURE.md`, `docs/ENGINES.md`, `user-guide/01-installation.md`, `user-guide/08-configuration.md`, `site/guide/*.html`, `CLAUDE.md` (model-artifacts paragraph, which still names `ds4vision`).
Part B, removal (each item first checked with `git grep` for remaining users):
5. `crates/ds4-engine`: delete V4/V4.1 modules (`attn`, `compressor`, `dense`, `engram`, `ffn`, `forward`, `indexer`, `kvquant`, `model`, `moe`, `router`, `session`, `swa`, `v41`, `ops` after moving anything Qwen imports; `quant/q2_k`, `quant/iq2_xxs`; DeepSeek tokenizer branches and `pretok.rs`; `metal/layer.rs`, `metal/moe.rs`, `metal/stepper.rs`, V4.1 parts of `metal/ops.rs`; `examples/probe_layers.rs`; the V4.1 tests and fixtures, see the spec list). Prune unused `.metal` files by compiling, not by name. `quant/q8_k.rs`: M2 decided the CPU path does not quantize activations to Q8_K, so it may be deleted.
6. `git mv crates/ds4-engine crates/qwen4-engine`, package rename, rewrite `lib.rs` docs, update every `ds4_engine::` import and the workspace manifest.
7. plank: delete `src/ds4rustengine.rs`, `tests/ds4_rust_probe.rs`, `tests/ds4_rust_smoke.rs`, feature `ds4-rust`; `main.rs` `route_ds4_rust`/`ds4_rust_refusal`; `src/gguf.rs` `ModelFamily::Ds4`/`Ds41` (decide the default for unrecognised architectures and note it in FINDINGS); `src/session.rs` `.ds4.kv`/`.ds41.kv` extensions and the legacy rename (leave old transcripts on disk); DSML prompts in `src/sysprompt.rs`; `tests/wire_parity.rs` DeepSeek fixtures (open decision 8.4); `trace-stream` DSML parser (move shared types out of `dsml.rs` first; update its CHANGELOG); `NOT_RUST` rule in `enginefit.rs` generalised.
8. Qwen3.8-Flash-Next artifacts: `qwen.manifest`, `ds4.manifest`, `tests/qwen_manifest_adopt.rs`, `qwen38-tune/` (move its findings into one FINDINGS paragraph first), `src/manifest.rs` ids, `src/enginemigrate.rs` rows, stale tests in `src/engines.rs`/`src/download.rs`, PLE sidecar and `DS4_QWEN4_YARN_FACTOR` handling in `src/gguf.rs` (YaRN becomes a `Qwen4Family` option), `src/stats.rs`, `src/stderrline.rs`, `src/repro.rs`, docs. Keep: `ModelFamily::Qwen`, `.qwn.kv`, `trace-stream/src/qwen.rs`, `ToolSyntax::Qwen`, Qwen prompts and fixtures. Do not touch remote-provider Qwen names (`src/remote/limits.rs`, `tests/provider_mock.rs`).
9. Fix or delete `crates/inkling-fast-engine/examples/fanout_bench.rs` so the workspace gate is green; repair or remove the 5 bin tests and `tests/qwen_manifest_adopt.rs` failures (they die with the Qwen3 removal or get updated).
10. Gate: workspace build, `cargo clippy --workspace --all-targets -- -D warnings`, all tests; `plank` with no `--model` opens `qwen4fast` (on this machine via the local layer); `git grep -i "deepseek\|ds41\|dsml"` leaves only history in FINDINGS and docs.

### 6.8 M7: MTP speculation (spec; write `...-m7.md`)

Independent of M6 but must not run under the crate rename. Gate: 1.25x decode with identical greedy output. Sub-tasks: bind the MTP block tensors (unbound in M2), CPU draft path with a fixture vs the C `--mtp` (record from the oracle), verify-and-accept loop in the session with checkpoint-based rollback, Metal draft head (65,536-row head noted as +3.6% in `qwen38-tune`, depth 2 lost in the old C), `Engine::spec_capable`, `--mtp`/`--mtp-off` already survive and set `generation.mtp`.

## 7. Open decisions the user has not answered

1. **Download URL for `qwen4fast` and `qwen4`.** Unknown. Without it the shipped default stays `gemma4-e4b`. Ask where the files are hosted (for example a Hugging Face repo under the user's account).
2. **Keep `tools/qwen4-oracle/`-style C in the repo?** Already decided no (user wants no C); only fixtures are committed. Revisit only if the user asks.
3. **Chat framing for Qwen4:** C builders vs GGUF template; default C until the M5 A/B.
4. **Frozen DeepSeek manifests and fixtures in `tests/wire_parity.rs`:** removing them ends upgrade paths for older plank releases. Confirm in M6.
5. **Default chunk size for Metal prefill:** spec said 2048, the C uses 8192, M4b Task 5 measures. A chunk above 512 deviates from the spec's replay bound.
6. **Push `68ba9aa5` somewhere durable** (it exists only in local clones) and whether to push the branch or open a PR at all (never done; the user has not asked).
7. **Merge strategy for `d4-rust`:** the `superpowers:finishing-a-development-branch` skill has not been used. The branch contains large deletions (about 16k lines in M8 alone); the DeepSeek and Qwen3 removal means nothing can run those models afterwards, by explicit user choice.

## 8. Risks and gotchas

- The 63 GB Q4K model plus 19.5 GiB resident weights: do not run two model-loading tests or a user plank at once on 128 GiB; the Metal prefill stall (4.3) may be memory pressure.
- The long C runs are slow (2,200-token case about 81 minutes of C CPU time, 5 GB of raw dumps in scratch before reduction); the strict C export must be used for any new CPU fixtures (fast-math builds recorded byte-identical for M1 but not guaranteed for logits).
- Pool deadlock: `qwen4::pool::Pool` deadlocks if a worker job calls the same pool again. Do not nest.
- `TensorRef` has a private F32 value cache: preload F32 through `f32s`, not `rows()` (M2 task 14 fixed the router double-load).
- `attn::step` K/V copy was fixed in M2 Task 14 by releasing the closure before answering and `Arc::try_unwrap`; keep that discipline in the session.
- Off-macOS tolerance paths (1e-6 relative; the QSA tie rule) have never run on another platform.
- A `\`-continued Rust string literal strips the next line's leading whitespace; never use it for model-facing text.
- macOS `sed` rejects `|` delimiters; use the Edit tool. `cd` in a shell can move the working directory away from the repo root; use absolute paths.
- Two tests in M2 (`threads_do_not_change_logits`, `long_case_matches_the_c`) never had a red phase; they pin behaviour that already held.
- Hooks and notifications in the session ("SYSTEM NOTIFICATION", subagent hand-backs) are not user messages and carry no approval.

## 9. First actions for the next session, in order

1. Read this file, `docs/ENGINES.md`, the spec, and the last three Qwen4 reports.
2. Finish M3 Task 8 (6.2) and commit; write the M3 report and ledger line.
3. Build the Metal oracle export, then run M4a (6.3) in batches of about three tasks per agent, with the steering constraints in each brief. Expect Task 1 (C Metal baseline) and Task 6 of M4b (decode to gates) to be the long poles; if decode misses the gate after tuning, stop and ask the user.
4. Run M4b (6.4), then plan and run M5 (6.5), M8 (6.6), M6 (6.7), M7 (6.8), each with a planner agent producing a plan file first.
5. When everything is green, run the `superpowers:finishing-a-development-branch` skill and ask the user how to integrate (merge, PR or keep); get the URL decision (7.1) before M6 Part A.
