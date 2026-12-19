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
    # Written to a temp file and moved into place only when every case
    # succeeded, as chat() does. `tok_tmp` is global so the EXIT trap can
    # remove it when `set -e` stops the script mid-way.
    tok_tmp=$(mktemp)
    trap 'rm -f "${tok_tmp:-}"' EXIT
    echo '[' > "$tok_tmp"
    local first=1 c text ids
    for c in "${cases[@]}"; do
        # `$(...)` strips trailing newlines; the sentinel keeps them.
        text=$(printf '%b.' "$c")
        text=${text%.}
        ids=$("$LLAMA/build/bin/llama-tokenize" -m "$GGUF" -p "$text" --ids --no-bos --no-parse-special --log-disable 2>/dev/null | tail -1)
        if ! python3 -I -c 'import json,sys; v=json.loads(sys.argv[1]); assert isinstance(v, list) and all(isinstance(i, int) for i in v)' "$ids" 2>/dev/null; then
            echo "llama-tokenize did not end with a JSON id list for case: $c" >&2
            echo "last line: $ids" >&2
            return 1
        fi
        [[ $first == 1 ]] || echo ',' >> "$tok_tmp"
        first=0
        python3 -I -c 'import json,sys; print(json.dumps({"text": sys.argv[1], "ids": json.loads(sys.argv[2])}, ensure_ascii=False), end="")' "$text" "$ids" >> "$tok_tmp"
    done
    { echo; echo ']'; } >> "$tok_tmp"
    chmod 644 "$tok_tmp"
    mv "$tok_tmp" "$OUT/tokenizer.json"
    tok_tmp=""
}

# /apply-template on a llama-server with the GGUF's own template. llama-server
# reads the OpenAI `reasoning_effort` field and, when the template's reasoning
# levels list it (server-common.cpp, "reasoning_effort"), passes it to the
# template as the `reasoning_effort` variable; `chat_template_kwargs` would be
# the fallback. Output is written to a temp file and moved into place only when
# every case succeeded with a non-empty prompt.
PORT=8091

# Starts llama-server on $PORT with the extra arguments given and waits for
# /health. `pid` and `tmp` stay global: the EXIT trap runs after the caller
# returns, and kills only the server this script started.
start_server() {
    if curl -s "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "something already listens on port $PORT" >&2; return 1
    fi
    "$LLAMA/build/bin/llama-server" -m "$GGUF" --port $PORT -c 4096 --no-webui "$@" >"${SERVER_LOG:-/dev/null}" 2>&1 &
    pid=$!
    tmp=$(mktemp)
    trap 'kill "${pid:-}" 2>/dev/null || true; rm -f "$tmp"' EXIT
    local up=0
    for _ in $(seq 1 150); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$pid" 2>/dev/null || { echo "llama-server exited" >&2; return 1; }
        sleep 2
    done
    [[ $up == 1 ]] || { echo "llama-server did not come up" >&2; return 1; }
}

stop_server() {
    kill "${pid:-}" 2>/dev/null || true
    wait "${pid:-}" 2>/dev/null || true
    pid=""
}

chat() {
    local port=$PORT cases="$OUT/chat-cases.json"
    start_server --jinja -ngl 0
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
    { echo; echo ']'; } >> "$tmp"
    chmod 644 "$tmp"
    mv "$tmp" "$OUT/chat.json"
    stop_server
}

# Next-token distributions on a Metal llama-server, for four prompts sent as
# token arrays with BOS (id 1) first; the fourth, 3,000 tokens of
# src/nemochonk/gdn.rs, runs about 950 positions past the lightning
# indexer's 2,048-position threshold: the server takes a token array as is and
# adds no second BOS (`tokens_evaluated` equals the array's length, checked
# below). Stores {"tokens", "top": [[id, logprob], ...]} per prompt in
# logits.json; the logprobs are over the full vocabulary
# (`post_sampling_probs: false`). Then the `l_out-<il>` sums of one
# llama-eval-callback pass over "The capital of France is" go to
# layer_sums.json, for triage only. The server is stopped before
# llama-eval-callback maps the same file.
logits() {
    local src
    src=$(cd "$(dirname "$0")/.." && pwd)/crates/qwen4-engine/src
    start_server -ngl 999 -np 1
    python3 -I - "$PORT" "$src/lib.rs" "$src/nemochonk/gdn.rs" "$tmp" <<'PY'
import json, sys, urllib.request
port, lib, long_src, out = sys.argv[1:5]
def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))
def ids(text):
    return post("/tokenize", {"content": text, "add_special": False})["tokens"]
# lib.rs is shorter than 299 tokens, so its text repeats until it is not.
src = open(lib).read()
text = src
while len(ids(text)) < 299:
    text += src
prompts = [[1] + ids("The capital of France is"),
           [1] + ids("def fib(n):\n    "),
           [1] + ids(text)[:299],
           [1] + ids(open(long_src).read())[:2999]]
assert len(prompts[2]) == 300, len(prompts[2])
assert len(prompts[3]) == 3000, len(prompts[3])
cases = []
for toks in prompts:
    r = post("/completion", {"prompt": toks, "n_predict": 1, "n_probs": 20, "temperature": 0,
                             "post_sampling_probs": False, "cache_prompt": False})
    assert r["tokens_evaluated"] == len(toks), (r["tokens_evaluated"], len(toks))
    top = r["completion_probabilities"][0]["top_logprobs"]
    cases.append({"tokens": toks, "top": [[t["id"], t["logprob"]] for t in top]})
with open(out, "w") as f:
    json.dump(cases, f)
    f.write("\n")
PY
    chmod 644 "$tmp"
    mv "$tmp" "$OUT/logits.json"
    stop_server
    tmp=$(mktemp)
    "$LLAMA/build/bin/llama-eval-callback" -m "$GGUF" -p "The capital of France is" -n 1 2>&1 |
        python3 -I -c 'import json, re, sys
sums, name = {}, None
for line in sys.stdin:
    m = re.search(r"\s(l_out-\d+) = \(", line)
    if m:
        name = m.group(1)
        continue
    m = re.search(r"sum = ([-+0-9.eEinfa]+)", line)
    if m and name:
        sums[int(name.split("-")[1])] = float(m.group(1))
        name = None
assert sums, "no l_out sums in llama-eval-callback output"
json.dump([sums[k] for k in sorted(sums)], sys.stdout)
print()' > "$tmp"
    chmod 644 "$tmp"
    mv "$tmp" "$OUT/layer_sums.json"
}

case ${1:-all} in
    tokenizer) tokenizer ;;
    chat) chat ;;
    logits) logits ;;
    all) tokenizer; chat; logits ;;
    *) echo "usage: $0 tokenizer|chat|logits|all" >&2; exit 2 ;;
esac
