#!/usr/bin/env bash
# NemoChonk Nano baseline on llama.cpp (the reference until the native engine lands).
#
#   bench/nemochonk-baseline.sh bench          # llama-bench pp512/tg128 at depth 0, 16K and 32K
#   bench/nemochonk-baseline.sh spec [N] [R]   # server decode, no MTP vs MTP draft N (default 3), R rounds (default 3)
#   bench/nemochonk-baseline.sh serve [mtp]    # leave llama-server up on $PORT for plank
#
# Drive plank against a served model with:
#   plank --provider openai --base-url http://127.0.0.1:$PORT/v1 --model nemochonk
set -euo pipefail

# LLAMA is the llama.cpp checkout, as in tools/nemochonk_fixtures.sh.
LLAMA=${LLAMA:-$HOME/Code/llama.cpp}
BIN=$LLAMA/build/bin
DIR=${NEMOCHONK_DIR:-$HOME/.plank/models/nemochonk}
MAIN=$DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
MTP=$DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
PORT=${PORT:-8089}
CTX=${CTX:-65536}

# Sets ARGS (bash 3.2 has no mapfile).
server_args() {
    ARGS=(-m "$MAIN" --jinja -c "$CTX" -ngl 999 --port "$PORT" --no-webui)
    if [[ ${1:-} == mtp ]]; then
        ARGS+=(-md "$MTP" --spec-type draft-mtp --spec-draft-n-max "${2:-3}")
    fi
}

# Refuses to start a server when something already listens on $PORT: the
# health checks below would otherwise measure that process instead.
port_free() {
    if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 ||
        curl -s "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "something already listens on port $PORT" >&2
        return 1
    fi
}

# Waits for /health, giving up as soon as the server process ($SERVER) exits.
wait_ready() {
    for _ in $(seq 1 600); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        if ! kill -0 "$SERVER" 2>/dev/null; then
            echo "llama-server exited before it came up; see ${TMPDIR:-/tmp}/nemochonk-server.log" >&2
            return 1
        fi
        sleep 1
    done
    echo "llama-server did not come up on $PORT" >&2
    return 1
}

# One fixed coding prompt, greedy, 512 tokens; prints the server's own timings.
measure() {
    local label=$1
    curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d '{
        "messages": [{"role": "user", "content": "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>, with tests. Code only."}],
        "max_tokens": 512, "temperature": 0, "reasoning_effort": "low"
    }' | python3 -c '
import json, sys
t = json.load(sys.stdin)["timings"]
draft, acc = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
rate = "  accept %d/%d (%.0f%%)" % (acc, draft, 100 * acc / draft) if draft else ""
print("%s: decode %d tok @ %.2f t/s%s" % (sys.argv[1],
      t["predicted_n"], t["predicted_per_second"], rate))' "$label"
}

run_server() {
    server_args "$@"
    port_free
    "$BIN/llama-server" "${ARGS[@]}" >"${TMPDIR:-/tmp}/nemochonk-server.log" 2>&1 &
    SERVER=$!
    trap 'kill $SERVER 2>/dev/null || true' EXIT
    wait_ready
}

case ${1:-bench} in
bench)
    "$BIN/llama-bench" -m "$MAIN" -p 512 -n 128 -d 0,16384,32768 -r 3 -o md
    ;;
spec)
    # Alternate the two configurations so drift (thermals, a backup) hits both.
    n=${2:-3}
    for round in $(seq 1 "${3:-3}"); do
        run_server
        measure "warm-up" >/dev/null
        measure "round $round no-mtp "
        kill $SERVER; wait $SERVER 2>/dev/null || true
        run_server mtp "$n"
        measure "warm-up" >/dev/null
        measure "round $round mtp n=$n"
        kill $SERVER; wait $SERVER 2>/dev/null || true
    done
    ;;
serve)
    server_args "${2:-}" "${3:-3}"
    port_free
    exec "$BIN/llama-server" "${ARGS[@]}"
    ;;
*)
    sed -n '2,10p' "$0"
    exit 2
    ;;
esac
