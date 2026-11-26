#!/bin/sh
# Usage: tools/build_oracle_dump.sh <llama.cpp checkout with a built ./build>
# Builds oracle_dump and oracle_generate into <checkout>/build/bin.
set -eu
L="$1"
for tool in oracle_dump oracle_generate; do
  c++ -std=c++17 -O1 "$(dirname "$0")/$tool.cpp" \
    -I"$L/include" -I"$L/ggml/include" -I"$L/common" -I"$L/vendor" \
    -L"$L/build/bin" -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,"$L/build/bin" \
    -o "$L/build/bin/$tool"
  echo "$L/build/bin/$tool"
done
