#!/bin/sh
# Runs the Inkling adapter's real-file tests, one cargo process per test,
# release build. Usage: tools/inkling_lib_real.sh <label>
# Needs INKLING_UNSLOTH_GGUF (and INKLING_MAINLINE_GGUF for the mainline
# test); a test whose variable is unset prints SKIPPED and passes.
# The last run repeats the Unsloth two-turn test under PLANK_INKLING_EXACT=0,
# whose log shows kv_truncates_exactly false.
# Logs: ${INKLING_B3_LOGS:-$HOME/.cache/inkling-b3}/lib-<label>/<test>.txt
set -eu
label=$1
out="${INKLING_B3_LOGS:-$HOME/.cache/inkling-b3}/lib-$label"
mkdir -p "$out"
load=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/')
case $(awk -v l="$load" 'BEGIN{print (l < 1.0) ? "q" : "n"}') in
    q) quiet="QUIET (1-minute load $load)" ;;
    *) quiet="NOT QUIET (1-minute load $load)" ;;
esac
echo "$quiet" | tee "$out/load.txt"
fail=0
for run in unsloth_a_call_written_as_answer_text unsloth_two_turns_reuse_the_first \
           mainline_two_turns_reuse_the_first \
           unsloth_a_snapshot_resumes_and_a_divergence_truncates \
           unsloth_side_pass_cost_at_two_depths unsloth_a_tool_call_round_trip \
           unsloth_two_turns_reuse_the_first:exact0; do
    t=${run%%:*}
    log="$out/$t.txt"
    exact=1
    if [ "$run" != "$t" ]; then
        log="$out/$t.exact0.txt"
        exact=0
    fi
    echo "== $run"
    # a filter that matches nothing also exits 0, so the log must say one passed
    if PLANK_NO_DS4=1 PLANK_INKLING_EXACT=$exact cargo test --release --lib -- --ignored \
        --nocapture --test-threads 1 --exact "inklingengine::real_tests::$t" >"$log" 2>&1 \
        && grep -q "test result: ok. 1 passed" "$log"; then
        grep -E "SKIPPED|opened in|turn [12]|probe|get_kv|set_kv|after|U1 depth|PLAIN-TEXT|TOOL CALL|PARSED|RESULT|reply [12]|test result" "$log" || true
    else
        echo "FAILED: see $log"
        fail=1
    fi
done
exit $fail
