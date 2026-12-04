#!/bin/sh
# Prints the engines.json target entry for one plugin binary:
#   plugin-catalog-entry.sh <binary> <url>
# -> {"url":"<url>","bytes":<size>,"sha256":"<hex>"}
#
# With a ds4 family it prints that family's whole `plugins` entry instead,
# the target keyed by the triple in the binary's `ds4-plugin-<triple>` name:
#   plugin-catalog-entry.sh <binary> <url> ds4-deepseek|ds4-qwen [<version>]
# -> {"ds4-deepseek":{"version":1,"binary":"ds4-plugin","syntax_id":"dsml41",
#     "targets":{"<triple>":{"url":...,"bytes":...,"sha256":...}}}}
# One ds4 binary serves several families but a catalog entry carries a single
# `syntax_id`, so each family is its own entry pointing at the same binary.
set -eu

usage() {
    echo "usage: plugin-catalog-entry.sh <binary> <url> [ds4-deepseek|ds4-qwen [<version>]]" >&2
    exit 2
}
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    usage
fi
bin=$1
url=$2
family=${3:-}
version=${4:-1}
syntax=
case "$family" in
    "") [ "$#" -le 2 ] || usage ;;
    ds4-deepseek) syntax=dsml41 ;;
    ds4-qwen) syntax=qwen ;;
    *) echo "plugin-catalog-entry.sh: unknown family: $family" >&2; exit 2 ;;
esac
case "$version" in
    "" | *[!0-9]*) echo "plugin-catalog-entry.sh: version must be a number: $version" >&2; exit 2 ;;
esac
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

if [ -z "$family" ]; then
    printf '{"url":"%s","bytes":%s,"sha256":"%s"}\n' "$url" "$bytes" "$sha"
    exit 0
fi

triple=${bin##*/}
case "$triple" in
    ds4-plugin-*) triple=${triple#ds4-plugin-}; triple=${triple%.exe} ;;
    *) echo "plugin-catalog-entry.sh: a ds4 binary is named ds4-plugin-<triple>: $bin" >&2; exit 1 ;;
esac
printf '{"%s":{"version":%s,"binary":"ds4-plugin","syntax_id":"%s","targets":{"%s":{"url":"%s","bytes":%s,"sha256":"%s"}}}}\n' \
    "$family" "$version" "$syntax" "$triple" "$url" "$bytes" "$sha"
