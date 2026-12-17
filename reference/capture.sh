#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
    baseline|verification) ;;
    *) echo 'usage: bash reference/capture.sh baseline|verification' >&2; exit 2 ;;
esac
out=$(mktemp -d ".reference/$1.XXXXXXXX")
echo "Saving $1 to $out"
python3 -B reference/capture.py "$1" "$out"
python3 -B reference/check.py "--$1" "$out/session.jsonl"
