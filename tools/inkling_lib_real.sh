#!/bin/sh
# Runs the Inkling adapter's real-file tests, one cargo process per test,
# release build. Usage: tools/inkling_lib_real.sh <label>
# Needs INKLING_UNSLOTH_GGUF and INKLING_MAINLINE_GGUF. A test whose variable
# is unset prints SKIPPED and passes in cargo; here a SKIPPED line fails the
# run, as does a log that does not say exactly one test passed.
# Every test that opens an engine must log kv_truncates_exactly true; the
# last run repeats the Unsloth two-turn test under PLANK_INKLING_EXACT=0 and
# must log kv_truncates_exactly false, which checks only that the variable
# switches the flag (it compares nothing between the two runs).
# Logs: ${INKLING_LOGS:-${XDG_CACHE_HOME:-$HOME/.cache}/inkling-logs}/lib-<label>/<test>.txt
set -eu
if [ $# -ne 1 ]; then
    echo "usage: $0 <label>" >&2
    exit 2
fi
label=$1
out="${INKLING_LOGS:-${XDG_CACHE_HOME:-$HOME/.cache}/inkling-logs}/lib-$label"
mkdir -p "$out"
load=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/')
case $(awk -v l="$load" 'BEGIN{print (l < 1.0) ? "q" : "n"}') in
    q) quiet="QUIET (1-minute load $load)" ;;
    *) quiet="NOT QUIET (1-minute load $load)" ;;
esac
echo "$quiet" | tee "$out/load.txt"
fail=0
ran=0
for run in unsloth_a_call_written_as_answer_text unsloth_two_turns_reuse_the_first \
           mainline_two_turns_reuse_the_first \
           unsloth_a_snapshot_resumes_and_a_divergence_truncates \
           unsloth_closed_think_recovery_characterisation \
           unsloth_side_pass_cost_at_two_depths unsloth_a_tool_call_round_trip \
           unsloth_two_turns_reuse_the_first:exact0; do
    t=${run%%:*}
    log="$out/$t.txt"
    exact=1
    flag="kv_truncates_exactly true"
    if [ "$run" != "$t" ]; then
        log="$out/$t.exact0.txt"
        exact=0
        flag="kv_truncates_exactly false"
    fi
    # the tokenizer-only test opens no engine, so it logs no flag
    [ "$t" = unsloth_a_call_written_as_answer_text ] && flag=
    echo "== $run"
    why=
    # a filter that matches nothing also exits 0, so the log must say one passed
    if ! PLANK_NO_DS4=1 PLANK_INKLING_EXACT=$exact cargo test --release --lib -- --ignored \
        --nocapture --test-threads 1 --exact "inklingengine::real_tests::$t" >"$log" 2>&1; then
        why="the test failed"
    elif ! grep -q "test result: ok. 1 passed" "$log"; then
        why="the log does not say one test passed"
    elif grep -q "SKIPPED" "$log"; then
        why="the test was SKIPPED"
    elif [ -n "$flag" ] && ! grep -q "$flag" "$log"; then
        why="the log does not say $flag"
    fi
    grep -E "SKIPPED|opened in|turn [12]|probe|get_kv|set_kv|after|recovery|RECOVERY|side pass depth|PLAIN-TEXT|TOOL CALL|PARSED|RESULT|reply [12]|test result" "$log" || true
    if [ -n "$why" ]; then
        echo "FAILED ($why): see $log"
        fail=1
    else
        ran=$((ran + 1))
    fi
done
echo "$ran run(s) passed"
if [ "$ran" -eq 0 ]; then
    echo "FAILED: no test ran"
    fail=1
fi
exit $fail
