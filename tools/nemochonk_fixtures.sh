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

# /apply-template on a llama-server with the GGUF's own template. llama-server
# reads the OpenAI `reasoning_effort` field and, when the template's reasoning
# levels list it (server-common.cpp, "reasoning_effort"), passes it to the
# template as the `reasoning_effort` variable; `chat_template_kwargs` would be
# the fallback. Output is written to a temp file and moved into place only when
# every case succeeded with a non-empty prompt.
chat() {
    local port=8091 cases="$OUT/chat-cases.json"
    "$LLAMA/build/bin/llama-server" -m "$GGUF" --jinja --port $port -c 4096 -ngl 0 --no-webui >/dev/null 2>&1 &
    pid=$!
    tmp=$(mktemp)
    # pid and tmp stay global: the EXIT trap runs after this function returns.
    trap 'kill "$pid" 2>/dev/null || true; rm -f "$tmp"' EXIT
    local up=0
    for _ in $(seq 1 150); do
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$pid" 2>/dev/null || { echo "llama-server exited" >&2; return 1; }
        sleep 2
    done
    [[ $up == 1 ]] || { echo "llama-server did not come up" >&2; return 1; }
    local n i
    n=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$cases")
    echo '[' > "$tmp"
    for ((i = 0; i < n; i++)); do
        local body resp
        body=$(python3 -I -c 'import json,sys; c=json.load(open(sys.argv[1]))[int(sys.argv[2])]; d={"messages": c["messages"], "reasoning_effort": c["effort"]}
if c["tools"]: d["tools"]=c["tools"]
print(json.dumps(d))' "$cases" "$i")
        resp=$(printf '%s' "$body" | curl -sf -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$port/apply-template")
        [[ $i == 0 ]] || echo ',' >> "$tmp"
        python3 -I -c 'import json,sys
c=json.load(open(sys.argv[1]))[int(sys.argv[2])]
p=json.loads(sys.argv[3])["prompt"]
assert p, "empty prompt"
print(json.dumps({"messages": c["messages"], "tools": c["tools"], "effort": c["effort"], "prompt": p}, ensure_ascii=False), end="")' "$cases" "$i" "$resp" >> "$tmp"
    done
    echo; echo ']' >> "$tmp"
    chmod 644 "$tmp"
    mv "$tmp" "$OUT/chat.json"
}

case ${1:-all} in
    tokenizer) tokenizer ;;
    chat) chat ;;
    all) tokenizer; chat ;;
    *) echo "usage: $0 tokenizer|chat|logits|all" >&2; exit 2 ;;
esac
