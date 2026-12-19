#!/usr/bin/env bash
# Regenerates crates/qwen4-engine/tests/fixtures/nemochonk/*.json from llama.cpp.
#   tools/nemochonk_fixtures.sh tokenizer|chat|logits|all
set -euo pipefail
LLAMA=${LLAMA:-$HOME/Code/llama.cpp}
GGUF=${NEMOCHONK_GGUF:-$HOME/.plank/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
OUT=$(cd "$(dirname "$0")/.." && pwd)/crates/qwen4-engine/tests/fixtures/nemochonk
mkdir -p "$OUT"
cmake --build "$LLAMA/build" -j --target llama-tokenize llama-server llama-eval-callback >/dev/null

tokenizer() {
    local cases=(
        "Hello, world!" "HTTPServer parseJSON" "1234567 and 89" "fn main() {\n    println!(\"hi\");\n}\n"
        "  leading spaces" "tabs\tand\r\nCRLF" "émigré naïve Ünïcödé" "日本語のテキスト" "emoji 🦀🚀 ok"
        "path/to/file.rs:42" "a  \n\nb" "x = y // comment" "[INST]not special in plain text[/INST]"
    )
    {
        echo '['
        local first=1
        for c in "${cases[@]}"; do
            local text ids
            text=$(printf '%b' "$c")
            ids=$("$LLAMA/build/bin/llama-tokenize" -m "$GGUF" -p "$text" --ids --no-bos --no-parse-special --log-disable 2>/dev/null | tail -1)
            [[ $first == 1 ]] || echo ','
            first=0
            python3 -I -c 'import json,sys; print(json.dumps({"text": sys.argv[1], "ids": json.loads(sys.argv[2])}, ensure_ascii=False), end="")' "$text" "$ids"
        done
        echo; echo ']'
    } > "$OUT/tokenizer.json"
}

case ${1:-all} in
    tokenizer) tokenizer ;;
    all) tokenizer ;;
    *) echo "usage: $0 tokenizer|chat|logits|all" >&2; exit 2 ;;
esac
