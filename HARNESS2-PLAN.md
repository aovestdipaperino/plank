# Harness² on plank: the second attempt

Local file, not committed. Written 2026-11-14 after rounds 1 to 10 on Qwen 3.8 (plank2) and Flint NVFP4 (flint2) adopted nothing that held up. The history is in the Tolaria note `google-harness2-for-plank.md`; this is the design for a run with a better chance of showing a real gain, and of showing an honest null.

## What rounds 1 to 10 taught

- One prompt passed 7/9 and then 3/9 on the same tasks (round10). Nine runs per arm cannot see a small gain.
- Rounds 3b, 6 and 10 each picked a winner from noisy runs, and each lost the gain on a re-measure.
- We tested transfer of one frozen edit, which the paper does not claim. The paper scores a same-task re-run and carries lessons forward through a library.
- Flint never calls skills, so the paper's strongest lever (skills, 5.3 points) was unreachable.
- The time sinks were plumbing: stream stalls, an out-of-credit key (HTTP 402) that burned sessions in under a second, hidden tests found by `find /`, a handoff nobody answered for 4 hours.

## Principles

1. Tune where a harness can help: recurring process failures, not capability gaps.
2. Measure the mechanism as well as the pass rate. Count the targeted events per run (`find /` calls, exit-127 errors, guard stops). They are close to noise-free.
3. Select and confirm on different data. The composer picks from the round's runs; the pick is re-measured on fresh seeds and fresh tasks.
4. Decide the metric, the sample size and the rule before running.
5. Put the levers where the model reaches them: always-on text and guard settings, not skills, unless plank loads a skill by trigger.
6. Make the plumbing fail loudly and early.

## Phase 0: plumbing (days)

Exit criterion: a round either finishes or stops within a minute of a fatal condition, and a trial cannot read the keys.

- [x] Plan written.
- [x] `pt tune round` stops at once on a provider auth or credit error (HTTP 401, 402, 403) in an editor or composer session, and says why. Done 2026-11-14, plank-replay-tune harness2 branch, with a test. (Round8 and round9 burned four sessions each on 402.)
- [x] Credit check before a hosted round starts. Done by the user, 2026-11-14.
- [x] Keys unreadable by a trial. Done 2026-11-14 (commit on plank-replay-tune harness2): the keys folder is set to mode 000 for the length of each trial and editor session and restored after, with a test. A Seatbelt rule was tried first and dropped: plank applies its own Seatbelt profile to `bash`, and a nested one is refused. Limits: it stops a filesystem search, not a model that runs `chmod`, and a crash mid-run leaves the folder at 000 (`chmod 700` restores it). The repo's own `tune-tasks/*/solution` and `hidden` folders are still readable; phase 1 should keep the pool outside the repo.
- [x] Editor and composer session handoff: `plank-replay-tune/scripts/handoff.sh` raises a macOS notification and a terminal bell when a session is waiting, and the plan is to pair it with `--editor-timeout 3600`. Done 2026-11-14 (round10 lost 24 hours to this).
- [ ] Keep tasks and keys outside any repo a trial can search.

## Phase 1: a task pool that can show a gain (1 week)

- About 40 short tasks (2 to 4 minutes each on Flint). Write them with the user as owner; the tuner never writes or hardens its own tasks.
- Calibrate: run the baseline 5 times on each. Keep tasks passing 30 to 70% of the time.
- Mine the baseline rollouts for recurring process failures. Record each as a named event with a detector (a grep over the rollout). These become the mechanism metrics.
- Freeze a confirmation split (about 15 tasks) that no editor, composer or library entry ever sees.

## Phase 2: a stream with a library (1 to 2 weeks)

- One round per task, as the paper does, over the tuning split. Width k up to 3 to 5 reference runs where the cost allows.
- The library is written after every round, adopted or not, with its measured verdict, and every later round reads it.
- Editors are told what reaches Flint: always-on prompt text, tool guidance and the guard switches. A plank feature that loads a skill when its trigger fires is a separate, optional change.
- Each round's save rule stays: the final arm must beat the reference, now on the mechanism metric as well as the mean score.

## Phase 3: confirm (a night or two of local Flint)

- Baseline against the stream's final harness on the confirmation split, paired (same task and seed), 3 repeats on about 15 tasks per arm and more if the effect is small. About 6 hours per 120 runs at 3 minutes each.
- Pre-registered: metric (mean score and the mechanism counts), n, and the rule (an effect with a confidence interval that excludes zero, or an honest null).
- Report the interval, not only the counts.

## Optional second experiment

A hosted mid-size executor, since the paper tunes frontier models. Same pool and stream, so the comparison is a change of executor only.

## Success and failure

- Success: the final harness beats the baseline on the confirmation split with an interval above zero, or removes a counted process failure without losing passes.
- A useful null: every named process failure is removed and the pass rate does not move. That says Flint's failures are capability, not process, and ends the work.

## Status

Phase 1 done 2026-11-17. 77 tasks measured on flint2 0.1.0 (runs cut at 1200 s): 15 in the 30 to 70% band, 3 hard, about 59 easy or too lightly measured. Split frozen in `/Users/enzo/Code/h2-pool/SPLIT.md`, built under `h2-pool/split/{tuning,confirm}/{tasks,keys}`: tuning 8 (chunked-body, chunk-decoder, wrap-cols, extract-cadence, retry-streak, canon-key, jail-join, tick-sched); confirmation 13 (7 band tasks plus 6 regression guards). Editors for phase 2: Claude subagents through `scripts/handoff.sh` (free; not comparable to the Sonnet and Opus editors of rounds 5 to 7) unless the user says otherwise.

Phase 2 blocker: `pt tune round` writes the library only when `pt tune promote` runs on a measured winner. The plan needs the library written after EVERY round, adopted or not, with its verdict, and read by later rounds. That is code to write before the stream can start.

Phase 1 update (2026-11-15): batch 1 is too easy for flint2 0.1.0 (22 of 25 first runs passed; the 3 failures each missed one hidden test). Calibration stopped. Batch 2 (24 harder tasks, `h2-pool/level7..10`) is being written with a brief aimed at interacting rules and state across calls, each with a quick-patch-still-fails check. Then calibrate batch 1 failures plus batch 2 together.

Phase 1 (2026-11-14): 28 draft tasks written by four authors into `/Users/enzo/Code/h2-pool/level3..6` (outside every repo), all pass `build.py --self-check`, none name a product. Built for calibration in `h2-pool/built/{tasks,keys}`. They are small (median about 50 lines of crate against 86 and 134 for the level1 and level2 tasks), so expect many to be too easy. Next: calibrate each 5 times on flint2 0.1.0 with `pt tune eval --hide h2-pool/level3 .. level6`, keep those passing 30 to 70%, freeze a confirmation split. Needs the user's go (about 7 hours of local Flint, machine must be clear of any other plank).

Phase 0 started 2026-11-14. Done: provider refusals stop the round, credit check (user), keys hidden from trials. Handoff alert done. Left: tasks and keys outside searchable repos (part of phase 1). No round may launch while the user's own plank is running (check `ps` first).

Phase 2 result (2026-11-21): stream rounds 1 and 3 ran (round 2 lost to unanswered editor handoffs). Round 1 chunked-body: kept parent. Round 3 extract-cadence: the composer adopted a "# Procedure" block (general candidate: 8/9) but the final arm re-measured 4/9 against reference 6/9, not saved. Same prompt, 8/9 then 4/9: selection noise again. The block did change behaviour (no `find /`, shorter drafting, median 321 s to 244 s) but not pass rate; edit-format errors were untouched by prose.

Phase 3 started 2026-11-21. Pre-registered before the run: baseline flint2 0.1.0 against the round 3 prompt (`confirm/flint2-r3`, the composed general block), 13 confirmation tasks, 3 repeats each, same runner, interleaved order, runs cut at 1200 s. Metric: mean score per task, then the mean of per-task paired differences; also median time. Rule: an effect with a 95% bootstrap interval over tasks that excludes zero, else an honest null. Script `h2-pool/run-confirm.sh`; output in the session folder `h2/confirm/out`.
