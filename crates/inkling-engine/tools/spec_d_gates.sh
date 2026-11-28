#!/bin/sh
# Spec D real-file gates: every test its own process (--exact,
# --test-threads 1), release build, output kept per run.
# Usage: tools/spec_d_gates.sh <label> [all|decode|prefill|verify|f16]
# Needs INKLING_MAINLINE_GGUF and INKLING_UNSLOTH_GGUF (see LAYOUTS.md).
set -eu
label=$1
set_=${2:-decode}
: "${INKLING_MAINLINE_GGUF:?set INKLING_MAINLINE_GGUF}"
: "${INKLING_UNSLOTH_GGUF:?set INKLING_UNSLOTH_GGUF}"
cd "$(dirname "$0")/.."
out=${SPEC_D_LOGS:-/tmp/spec-d}/gates-$label
mkdir -p "$out"
# only the f16 set runs on the f16 cache; an inherited setting must not
# turn another set into an f16 run
if [ "$set_" != f16 ]; then
    unset INKLING_KV_F16
fi
fail=0
run() {
    file=$1
    name=$2
    echo "== $file::$name"
    if cargo test -q --release -p inkling-engine --features candle --test "$file" -- \
        --ignored --nocapture --test-threads 1 --exact "$name" >"$out/$name.txt" 2>&1 \
        && grep -q '1 passed' "$out/$name.txt"; then
        echo "ok"
    else
        echo "FAILED or no test ran (full output in $out/$name.txt)"
        fail=1
    fi
    grep -E 'rel_rms|worst|vs |truncat|greedy|differing|tok/s|SKIPPED|running on|panicked|not gated' "$out/$name.txt" || true
}
decode() {
    run decode_oracle mainline_metal_decode_matches_llama_cpp_and_the_scalar_token_for_token
    run decode_oracle unsloth_metal_decode_matches_the_scalar_token_for_token
    run session_oracle mainline_metal_greedy_matches_llama_cpp
    run session_oracle unsloth_metal_greedy_equals_unsloth_scalar_greedy
    run session_oracle unsloth_metal_agrees_with_mainline_metal
    run session_oracle metal_truncation_on_the_real_file
    run session_oracle metal_truncation_on_the_unsloth_file
    run session_oracle mainline_metal_decode_routes_match_the_scalar_reference
    run session_oracle unsloth_metal_decode_routes_match_the_scalar_reference
}
prefill() {
    run session_oracle metal_prefill_matches_result_output
    run session_oracle metal_prefill_matches_the_scalar_reference
    run session_oracle metal_prefill_with_f32_dense_weights_matches_the_native_path
}
# The f16 cache's set (INKLING_KV_F16=1): the decode set's token and argmax
# gates only. Their logits, state and truncation figures are printed, not
# gated. The two router-pick tests are left out: they fail under f16 by
# design (LAYOUTS.md "Optional f16 K/V cache").
f16() {
    export INKLING_KV_F16=1
    run decode_oracle mainline_metal_decode_matches_llama_cpp_and_the_scalar_token_for_token
    run decode_oracle unsloth_metal_decode_matches_the_scalar_token_for_token
    run session_oracle mainline_metal_greedy_matches_llama_cpp
    run session_oracle unsloth_metal_greedy_equals_unsloth_scalar_greedy
    run session_oracle unsloth_metal_agrees_with_mainline_metal
    run session_oracle metal_truncation_on_the_real_file
    run session_oracle metal_truncation_on_the_unsloth_file
}
verify() {
    run verify_oracle mainline_verify_equals_sequential_decode
    run verify_oracle unsloth_verify_equals_sequential_decode
}
case $set_ in
    decode) decode ;;
    prefill) prefill ;;
    verify) verify ;;
    f16) f16 ;;
    all) decode; prefill; if [ -f tests/verify_oracle.rs ]; then verify; fi ;;
    *) echo "unknown set $set_"; exit 2 ;;
esac
echo "logs in $out"
exit $fail
