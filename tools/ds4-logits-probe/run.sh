#!/bin/sh
# Build the per-layer V4.1 probe (probe.c) in a temp dir and run it.
# Usage: run.sh <model.gguf> <out-dir> <case> <token>...
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
ds4="$root/refs/ds4"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ds4-logits-probe.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
# The production flags of refs/ds4/Makefile on macOS.
CFLAGS="-O3 -ffast-math -Wall -Wextra -std=c99 -D_GNU_SOURCE -fno-finite-math-only -w -I$ds4"
for f in ds4_image ds4_distributed ds4_tp ds4_ssd ds4_layer_pack ds4_engram; do
    cc $CFLAGS -c "$ds4/$f.c" -o "$tmp/$f.o"
done
cc -O3 -ffast-math -fobjc-arc -w -I"$ds4" -c "$ds4/ds4_metal.m" -o "$tmp/ds4_metal.o"
cc $CFLAGS "$here/probe.c" "$tmp"/ds4_*.o -o "$tmp/probe" -lm -pthread \
   -framework Foundation -framework Metal
out=$(cd "$2" && pwd)
model=$1
shift 2
cd "$ds4"
"$tmp/probe" "$model" "$out" "$@"
