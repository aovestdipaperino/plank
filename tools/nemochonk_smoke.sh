#!/bin/sh
# Copyright (c) 2026 Enzo Lombardi
# SPDX-License-Identifier: MIT
#
# End-to-end smoke test of plank on a NemoChonk GGUF (Metal on macOS, the
# CPU elsewhere; each run's "model ready" line names the device): a plain
# answer (the cold first launch), a second launch that must restore the
# system-prompt checkpoint instead of prefilling it, a prompt that should make
# the model call a tool, and a `fix` run that must edit calc.py so its sub
# subtracts. Every reply is also checked for leaked control tokens ([INST],
# [TOOL_CALLS], [THINK], </s> and the rest); each leak counts as a failure.
# Headless (--ui console -p), release binary, in a scratch HOME so the real
# ~/.plank is never touched.
# Usage: tools/nemochonk_smoke.sh <model.gguf> [label]
# Logs: ${NEMOCHONK_LOGS:-${XDG_CACHE_HOME:-$HOME/.cache}/nemochonk-logs}/smoke-<label>/
# Each run's stderr is stamped with seconds since launch (<name>.err). The
# script reports what happened; it exits non-zero when the binary fails, the
# disk runs low, a reply leaks a control token, or the fix run does not fix.
# Every launch also lists the KV blobs it left (the system-prompt checkpoint
# and the session payload, with their sizes) before the session blob is
# deleted.
# On Metal the engine prefills at about 130 tokens per second, so the whole
# script takes a few minutes; the CPU engine prefills at about 2, where the
# cold first launch alone can take half an hour and the script one to two
# hours.
# NEMOCHONK_SMOKE_CTX overrides the window (default 8192).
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
[ -x "$bin" ] || { echo "build first: cargo build --release -p plank" >&2; exit 2; }
out="${NEMOCHONK_LOGS:-${XDG_CACHE_HOME:-$HOME/.cache}/nemochonk-logs}/smoke-$label"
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
    ctx=${3:-${NEMOCHONK_SMOKE_CTX:-8192}}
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
    # A raw control token in the reply means the family's output filter let
    # one through: [THINK] must reach the console as <think>, the others never.
    leaks=$(grep -Eo '\[(INST|/INST|TOOL_CALLS|ARGS|THINK|/THINK|TOOL_RESULTS)\]|</s>' "$out/$name.out" 2>/dev/null | sort | uniq -c | tr -s ' ' | tr '\n' ';' || true)
    if [ -n "$leaks" ]; then
        echo "   LEAKED CONTROL TOKENS in $name.out:$leaks"
        failed=1
    else
        echo "   no leaked control tokens in $name.out"
    fi
    grep -E "model ready|context [0-9]+ tokens|System prompt|Updating|total time|maximum resident|peak memory" \
        "$out/$name.err" || true
    grep -E "generate: prompt=|sync_to_prefix" "$out/$name.kv.log" 2>/dev/null | head -6 || true
    grep -Ei "tok/s|tokens/s|prefill|decode" "$out/$name.err" | tail -4 || true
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
printf 'def sub(a, b): return a + b\n' >"$work/calc.py"
run fix "calc.py's sub is wrong. Fix it."
passes=$(grep -c "generate: prompt=" "$out/fix.kv.log" 2>/dev/null || true)
echo "   generate passes in the fix run: ${passes:-0}"
echo "   calc.py now: $(tr '\n' ' ' <"$work/calc.py")"
if grep -q "a - b" "$work/calc.py" && [ "${passes:-0}" -ge 2 ]; then
    echo "FIX: ok"
else
    echo "FIX: not shown, see $out/fix.out and $out/fix.err"
    failed=1
fi
exit $failed
