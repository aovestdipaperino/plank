#!/bin/sh
# Prints the engines.json target entry for one plugin binary:
#   plugin-catalog-entry.sh <binary> <url>
# -> {"url":"<url>","bytes":<size>,"sha256":"<hex>"}
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: plugin-catalog-entry.sh <binary> <url>" >&2
    exit 2
fi
bin=$1
url=$2
if [ ! -f "$bin" ]; then
    echo "plugin-catalog-entry.sh: no such file: $bin" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    sha=$(sha256sum "$bin" | cut -d ' ' -f 1)
elif command -v shasum >/dev/null 2>&1; then
    sha=$(shasum -a 256 "$bin" | cut -d ' ' -f 1)
else
    echo "plugin-catalog-entry.sh: need sha256sum or shasum" >&2
    exit 1
fi
bytes=$(wc -c < "$bin" | tr -d ' ')

printf '{"url":"%s","bytes":%s,"sha256":"%s"}\n' "$url" "$bytes" "$sha"
