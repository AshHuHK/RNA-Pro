#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
run=${1:?run id}
test ! -e SHA256SUMS && test ! -e ranks.tsv || exit 2
seen=0
while true; do
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  if grep -q '^Traceback' "$run.log"; then exit 5; fi
  count=$(grep -c '^DONE ' "$run.log" || :)
  if [[ $count -ge $((seen+6)) || $count == 36 ]]; then
    bash cpu.sh lock.py
    bash cpu.sh polish_batch.py guided > "guided_$count.log" 2>&1
    seen=$count
    echo "polish through $seen"
  fi
  if [[ -f "$run/SHA256SUMS" ]] && grep -q '^COMPLETE 36' "$run.log"; then break; fi
  sleep 6
done
bash cpu.sh polish_batch.py guided > guided_final.log 2>&1
bash cpu.sh extract_blind.py
bash cpu.sh lock.py "$run"|tee lock.log
sha256sum ranks.tsv budgets.tsv ratios.tsv lock.py contrasts.py audit_states.py > ranks.sha256
sha256sum poses/*/*/*/*/* > poses.sha256
sha256sum -c --quiet poses.sha256
test "$(wc -l < poses.sha256)" == 336
test "$(wc -l < ranks.tsv)" == 49
echo 'Ranked. Freeze complete'
bash cpu.sh repeat_blind.py all > repeat.log 2>&1 &
repeat=$!
(cd eval; bash run.sh all --workers 4 > all.log 2>&1)
wait "$repeat"
bash cpu.sh contrasts.py | tee contrasts.log
echo "CPU complete"
