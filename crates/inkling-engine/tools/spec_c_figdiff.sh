#!/bin/sh
# Compares the figure lines of two spec_d_gates.sh runs (two log
# directories). Timings are masked; everything else must be equal.
# Usage: tools/spec_c_figdiff.sh <dir A> <dir B>
# Compares the files both directories hold; a file only one side has is
# listed and does not fail the diff.
set -eu
a=$1
b=$2
fig() {
    grep -E 'rel_rms|worst|vs |truncat|greedy|differing|not gated|SKIPPED|panicked' "$1" \
        | sed -E 's/[0-9]+(\.[0-9]+)? ?(ms|us|s|tok\/s)([^a-z]|$)/<t> \2\3/g' || true
}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail=0
for f in "$a"/*.txt; do
    n=$(basename "$f")
    if [ ! -f "$b/$n" ]; then
        echo "only in $a: $n"
        continue
    fi
    fig "$f" >"$tmp/a"
    fig "$b/$n" >"$tmp/b"
    if ! diff "$tmp/a" "$tmp/b" >"$tmp/d"; then
        echo "== $n"
        cat "$tmp/d"
        fail=1
    fi
done
[ $fail -eq 0 ] && echo "figure lines equal"
exit $fail
