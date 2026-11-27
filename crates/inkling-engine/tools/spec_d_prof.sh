#!/bin/sh
# Spec D per-kernel GPU time: INKLING_PROF=kernels over 64 decode steps after
# a 256-token prompt (positions 256..320), per file. Shares are reliable,
# absolute times about 10% high (one encoder per dispatch).
# Usage: tools/spec_d_prof.sh <label>
set -eu
label=$1
: "${INKLING_MAINLINE_GGUF:?set INKLING_MAINLINE_GGUF}"
: "${INKLING_UNSLOTH_GGUF:?set INKLING_UNSLOTH_GGUF}"
cd "$(dirname "$0")/.."
out=${SPEC_D_LOGS:-/tmp/spec-d}/prof-$label
mkdir -p "$out"
for f in "$INKLING_MAINLINE_GGUF" "$INKLING_UNSLOTH_GGUF"; do
    n=$(basename "$f" .gguf)
    INKLING_PROF=kernels cargo run -q --release -p inkling-engine --features candle \
        --example bench -- "$f" 256 64 | tee "$out/kernels-$n.txt"
done
echo "logs in $out"
