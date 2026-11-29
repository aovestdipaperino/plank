#!/bin/sh
# End-to-end smoke test of plank on an Inkling-2-Mini GGUF: a plain answer
# (the cold first launch), a second launch that must restore the system-prompt
# checkpoint instead of prefilling it, and a prompt that should make the model
# call a tool. Headless (--ui console -p), release binary, in a scratch HOME so
# the real ~/.plank is never touched.
# Usage: tools/inkling_smoke.sh <model.gguf> [label]
# Logs: ${INKLING_LOGS:-${XDG_CACHE_HOME:-$HOME/.cache}/inkling-logs}/smoke-<label>/
# Each run's stderr is stamped with seconds since launch (<name>.err). The
# script reports what happened; it exits non-zero only when the binary fails
# or the disk runs low. Every launch also lists the KV blobs it left (the
# system-prompt checkpoint and the session payload, with their sizes) before
# the session blob is deleted.
# INKLING_SMOKE_EXTRA_CTX="13312 32768" adds one launch per window after the
# three runs, each `-p hi` at that `-c` in the same scratch home, so their
# resident sizes can be compared with the 16,384-position runs. 13,312 is
# the smallest window Inkling opens (inklingbudget::MIN_WINDOW); a smaller
# one is refused before the model loads ("too small for Inkling"), which
# reports as a failed launch.
set -eu
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: $0 <model.gguf> [label]" >&2
    exit 2
fi
case $1 in
    /*) model=$1 ;;
    *) model="$(pwd)/$1" ;;
esac
[ -f "$model" ] || { echo "no such model file: $model" >&2; exit 2; }
label=${2:-run}
root=$(cd "$(dirname "$0")/.." && pwd)
bin="$root/target/release/plank"
[ -x "$bin" ] || { echo "build first: PLANK_NO_DS4=1 cargo build --release -p plank" >&2; exit 2; }
out="${INKLING_LOGS:-${XDG_CACHE_HOME:-$HOME/.cache}/inkling-logs}/smoke-$label"
mkdir -p "$out"
# A scratch home WITH .plank inside: without it a development build falls
# back to the shared home and touches real user state.
H=$(mktemp -d)
mkdir "$H/.plank"
work=$(mktemp -d)
printf 'smoke line one\nsmoke line two\n' >"$work/notes.txt"
trap 'rm -rf "$H" "$work"' EXIT
trap 'exit 130' INT TERM
load=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/')
case $(awk -v l="$load" 'BEGIN{print (l < 1.0) ? "q" : "n"}') in
    q) quiet="QUIET" ;;
    *) quiet="NOT QUIET" ;;
esac
echo "$quiet (1-minute load $load); every timing below is $quiet" | tee "$out/load.txt"
failed=0
run() { # name, prompt, [window]
    name=$1
    ctx=${3:-16384}
    rm -f "$out/$name.kv.log" "$out/$name.status"
    start=$(date +%s)
    # stdout is the reply; stderr (plank's notes, then /usr/bin/time) is
    # stamped with seconds since launch.
    { (cd "$work" && HOME="$H" PLANK_KV_DEBUG="$out/$name.kv.log" \
        /usr/bin/time -l "$bin" --ui console -m "$model" -c "$ctx" --no-sandbox -p "$2" \
        2>&1 >"$out/$name.out" && echo 0 >"$out/$name.status" || echo $? >"$out/$name.status"); } |
        perl -MTime::HiRes=time -ne 'BEGIN{$s=time} printf "%7.2f %s", time-$s, $_' >"$out/$name.err"
    code=$(cat "$out/$name.status")
    if [ "$code" = 0 ]; then status=ok; else status="exit $code"; failed=1; fi
    echo "== $name (-c $ctx): $status in $(($(date +%s) - start)) s wall ($quiet)"
    grep -E "model ready|context [0-9]+ tokens|System prompt|Updating|total time|maximum resident|peak memory" \
        "$out/$name.err" || true
    grep -E "generate: prompt=|sync_to_prefix" "$out/$name.kv.log" 2>/dev/null | head -6 || true
    find "$H/.plank/kvcache" -name '*.kv_raw' -exec ls -l {} + 2>/dev/null |
        awk '{print "   kv blob " $5 " B " $NF}' | sed "s|$H/||" || true
    # A launch writes the system-prompt checkpoint once, and a multi-GB
    # session blob every time: keep the first, drop the others so three
    # launches fit on a nearly full disk.
    find "$H/.plank/kvcache" -name '*.kv_raw' ! -name 'sysprompt-*' -exec rm -f {} + 2>/dev/null || true
    free_kb=$(df -k "$H" | awk 'NR==2{print $4}')
    echo "   scratch home $(du -sh "$H" | cut -f1) after cleanup, $((free_kb / 1048576)) GiB free"
    if [ "$free_kb" -lt $((6 * 1048576)) ]; then
        echo "STOPPED: under 6 GiB free after $name"
        exit 1
    fi
}
run answer "Reply with exactly one word: the capital of France."
if grep -qi "paris" "$out/answer.out"; then echo "ANSWER: ok"; else echo "ANSWER: unexpected, see $out/answer.out"; fi
run again "Reply with exactly one word: the capital of Italy."
# Every launch warms the system prompt before its first generate, so the
# generate line's reuse is high either way. The checkpoint shows in stderr:
# a cold launch says "Updating system prompt cache...", a restored one not.
if grep -q "Updating system prompt cache" "$out/again.err"; then
    echo "SECOND LAUNCH: prefilled the system prompt again (checkpoint not restored)"
elif grep -q "Updating system prompt cache" "$out/answer.err"; then
    echo "SECOND LAUNCH: checkpoint restored (first launch prefilled, second did not)"
else
    echo "SECOND LAUNCH: neither launch says it prefilled the system prompt, see $out/*.err"
fi
grep -h "total time" "$out/answer.err" "$out/again.err" | sed 's/^/   first, then second: /' || true
run tool "Read the file notes.txt in the current directory and tell me its second line, verbatim."
passes=$(grep -c "generate: prompt=" "$out/tool.kv.log" 2>/dev/null || true)
echo "   generate passes in the tool run: ${passes:-0} (two or more means a pass after a tool result)"
if grep -q "smoke line two" "$out/tool.out" && [ "${passes:-0}" -ge 2 ]; then
    echo "TOOL ROUND TRIP: ok"
else
    echo "TOOL ROUND TRIP: not shown, see $out/tool.out and $out/tool.err"
fi
for c in ${INKLING_SMOKE_EXTRA_CTX:-}; do
    run "hi-$c" "hi" "$c"
done
exit $failed
