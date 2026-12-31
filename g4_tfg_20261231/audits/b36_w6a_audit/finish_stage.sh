#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../exp/w6a_protenix_v1def_g4
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
sha256sum --quiet -c analysis.sha256
if [ ! -f "$e/SHA256SUMS" ]; then bash cpu.sh seal36.py gpu; fi
(cd "$e"; sha256sum --quiet -c SHA256SUMS)
sha256sum "$e/SHA256SUMS" ../../exp/w6a_protenix_v2_g4/SHA256SUMS > archive_inputs.sha256
bash cpu.sh execution.py v1
bash cpu.sh grade.py v1 | tee v1_grade.log
bash cpu.sh grade.py v1 --repeat >v1_repeat.log 2>&1 &
repeat_id=$!
bash cpu.sh independent.py v1
bash cpu.sh summary36.py
bash cpu.sh contrasts.py
bash cpu.sh links.py
bash cpu.sh matrix.py
bash cpu.sh scale36.py
wait "$repeat_id"
tail -n 2 v1_repeat.log
echo 'CPU complete'
