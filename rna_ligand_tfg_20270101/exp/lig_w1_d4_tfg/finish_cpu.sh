#!/bin/bash
# Launch after first gate0 and before the last trial. No GPU access. Writes only in this experiment.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
run=${1:?pass gpua2 or run name}
test ! -e SHA256SUMS
test ! -e ranks.tsv
seen=0
while true; do
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  if grep -q '^Traceback' "$run.log"; then exit 5; fi
  count=$(grep -c '^DONE ' "$run.log" || :)
  if [[ $count -ge $((seen+5)) || $count == 45 ]]; then
    bash cpu.sh lock_diag.py
    bash cpu.sh polish_batch.py oracle > "oracle_$count.log" 2>&1
    seen=$count
    echo "polish through $seen"
  fi
  if [[ -f "$run/SHA256SUMS" ]] && grep -q '^COMPLETE 45' "$run.log"; then break; fi
  sleep 5
done
bash cpu.sh polish_batch.py oracle > oracle_final.log 2>&1
bash cpu.sh lock_diag.py "$run" | tee lock_diag.log
sha256sum ranks.tsv budgets.tsv lock_diag.py contrasts.py summarize.py > ranks.sha256
sha256sum poses/*/*/*/Diag_*/* > oracle.sha256
sha256sum -c --quiet oracle.sha256
test "$(wc -l < oracle.sha256)" == 360
test "$(wc -l < ranks.tsv)" == 55
test "$(wc -l < budgets.tsv)" == 46
echo "Ranked. Freeze complete"
bash cpu.sh repeat_blind.py oracle > repeat_oracle.log 2>&1 &
repeat=$!
(cd eval; bash run.sh all --expect-diag 45 --workers 4 > all.log 2>&1)
wait "$repeat"
bash cpu.sh summarize.py all > checks_all.log
cmp checks_all/d4.tsv checks_native/d4.tsv
cmp checks_all/top1_changes.tsv checks_native/top1_changes.tsv
bash cpu.sh contrasts.py | tee contrasts.log
echo "CPU complete"
