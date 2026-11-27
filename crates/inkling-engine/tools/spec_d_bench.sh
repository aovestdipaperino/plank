#!/bin/sh
# Spec D speed: decode (25-token prompt + 256 steps, 64-step windows) three
# times per file interleaved, then warm prefill repeats of 25 and 256 tokens.
# Usage: tools/spec_d_bench.sh <label>
set -eu
label=$1
: "${INKLING_MAINLINE_GGUF:?set INKLING_MAINLINE_GGUF}"
: "${INKLING_UNSLOTH_GGUF:?set INKLING_UNSLOTH_GGUF}"
cd "$(dirname "$0")/.."
out=${SPEC_D_LOGS:-/tmp/spec-d}/bench-$label
mkdir -p "$out"
echo "== top CPU consumers (wait if anything but this uses >10%)"
ps -Ao pcpu,comm -r | head -6
pgrep -l llama-server || true
cargo build -q --release -p inkling-engine --features candle --example bench
bench() { cargo run -q --release -p inkling-engine --features candle --example bench -- "$@"; }
for r in 1 2 3; do
    for f in "$INKLING_MAINLINE_GGUF" "$INKLING_UNSLOTH_GGUF"; do
        n=$(basename "$f" .gguf)
        echo "== decode $n run $r"
        INKLING_BENCH_WINDOW=64 bench "$f" 25 256 | tee "$out/decode-$n-$r.txt"
    done
done
for f in "$INKLING_MAINLINE_GGUF" "$INKLING_UNSLOTH_GGUF"; do
    n=$(basename "$f" .gguf)
    echo "== prefill $n"
    INKLING_BENCH_PREFILL_REPEAT=3 bench "$f" 25 1 | tee "$out/prefill25-$n.txt"
    INKLING_BENCH_PREFILL_REPEAT=2 bench "$f" 256 1 | tee "$out/prefill256-$n.txt"
done
echo "logs in $out"
