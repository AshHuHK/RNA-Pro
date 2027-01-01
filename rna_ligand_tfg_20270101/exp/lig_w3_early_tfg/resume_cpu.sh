#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --quiet -c poses.sha256
test "$(wc -l < poses.sha256)" == 120
test "$(wc -l < ranks.tsv)" == 19
bash cpu.sh repeat_blind.py all > repeat.log 2>&1 &
repeat=$!
bash eval/run.sh all --workers 4 >eval/all.log 2>&1
wait "$repeat"
bash cpu.sh compare.py |tee compare.log
echo "CPU complete"
