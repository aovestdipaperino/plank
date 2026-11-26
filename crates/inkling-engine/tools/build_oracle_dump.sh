#!/bin/sh
# Usage: tools/build_oracle_dump.sh <llama.cpp checkout with a built ./build>
set -eu
L="$1"
c++ -std=c++17 -O1 "$(dirname "$0")/oracle_dump.cpp" \
  -I"$L/include" -I"$L/ggml/include" -I"$L/common" -I"$L/vendor" \
  -L"$L/build/bin" -lllama -lllama-common -lggml -lggml-base -Wl,-rpath,"$L/build/bin" \
  -o "$L/build/bin/oracle_dump"
echo "$L/build/bin/oracle_dump"
