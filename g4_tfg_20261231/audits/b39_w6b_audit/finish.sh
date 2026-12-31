#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../exp/w6b_v1def_audit_runs
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
sha256sum --quiet -c analysis.sha256
grep -q '^COMPLETE oracleRun1 18$' "$e/oracleRun1.log"
bash cpu.sh execution.py oracle
bash cpu.sh grade.py oracle | tee oracle_grade.log
bash cpu.sh grade.py oracle --repeat > oracle_repeat.log 2>&1 &
rep=$!
bash cpu.sh independent.py oracle
bash cpu.sh oracle.py
bash cpu.sh safety39.py full
bash cpu.sh links.py
wait "$rep"
tail -n 2 oracle_repeat.log
echo 'ORACLE COMPLETE'
