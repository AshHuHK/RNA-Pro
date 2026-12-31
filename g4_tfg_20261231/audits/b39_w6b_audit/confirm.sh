#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../exp/w6b_v1def_audit_runs
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
sha256sum --quiet -c analysis.sha256
grep -q '^COMPLETE v1run1 38$' "$e/v1run1.log"
bash cpu.sh execution.py b
bash cpu.sh grade.py b | tee b_grade.log
bash cpu.sh grade.py b --repeat > b_repeat.log 2>&1 &
rep=$!
bash cpu.sh independent.py b
bash cpu.sh comparison.py
bash cpu.sh safety39.py noforce
bash cpu.sh scale39.py
wait "$rep"
tail -n 2 b_repeat.log
echo 'CONFIRM COMPLETE'
