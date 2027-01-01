#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
run=${1:?run}
test ! -e SHA256SUMS && test ! -e ranks.tsv || exit 3
seen=0
while true;do
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  if grep -q '^Traceback' "$run.log"; then exit 5; fi
  n=$(grep -c '^DONE ' "$run.log" || :)
  if (( n>=seen+4 ));then
    bash cpu.sh lock.py
    bash cpu.sh polish_batch.py guided >"guided_$n.log" 2>&1
    seen=$n
  fi
  if [[ -f "$run/SHA256SUMS" ]] && grep -q '^COMPLETE 12' "$run.log"; then break; fi
  sleep 6
done
bash cpu.sh polish_batch.py guided > guided_final.log 2>&1
bash cpu.sh lock.py "$run" |tee lock.log
sha256sum ranks.tsv budgets.tsv ratios.tsv lock.py compare.py > ranks.sha256
sha256sum poses/*/*/*/*/* >poses.sha256
sha256sum --quiet -c poses.sha256
test "$(wc -l < poses.sha256)" == 120
test "$(wc -l < ranks.tsv)" == 19
bash cpu.sh repeat_blind.py all > repeat.log 2>&1 &
repeat=$!
bash eval/run.sh all --workers 4 >eval/all.log 2>&1
wait "$repeat"
bash cpu.sh compare.py |tee compare.log
echo "CPU complete"
