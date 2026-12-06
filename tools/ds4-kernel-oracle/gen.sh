#!/bin/sh
# Build the C kernel oracle in a temp dir and write kernels.json.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ds4-kernel-oracle.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
out="$root/crates/ds4-engine/tests/fixtures/kernels.json"
# -U__ARM_NEON/-U__ARM_FEATURE_DOTPROD select ds4.c's portable scalar branches
# so the oracle is the same on every host; strict FP, no fast-math.
FLAGS="-DDS4_NO_GPU -U__ARM_NEON -U__ARM_FEATURE_DOTPROD -I$root/refs/ds4"
# ds4.c references symbols of its sibling CPU-core sources (CPU_CORE_OBJS in
# refs/ds4/Makefile); link exactly those, compiled into the temp dir.
for f in ds4_image ds4_distributed ds4_tp ds4_ssd ds4_layer_pack ds4_engram; do
    cc -O1 -w $FLAGS -c "$root/refs/ds4/$f.c" -o "$tmp/$f.o"
done
cc -O2 -ffp-contract=off -Wno-unused-function $FLAGS "$here/harness.c" "$tmp"/ds4_*.o \
   -o "$tmp/oracle" -lm -pthread
"$tmp/oracle" > "$tmp/kernels.json"
"$tmp/oracle" moe > "$tmp/moe.json"
"$tmp/oracle" engram > "$tmp/engram.json"
mkdir -p "$(dirname "$out")"
mv "$tmp/kernels.json" "$out"
mv "$tmp/moe.json" "$(dirname "$out")/moe.json"
mv "$tmp/engram.json" "$(dirname "$out")/engram.json"
echo "wrote $out, moe.json and engram.json"
