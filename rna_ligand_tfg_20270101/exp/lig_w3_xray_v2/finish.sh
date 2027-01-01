#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
run=${1:?run}
test ! -e SHA256SUMS && test ! -e matrix.tsv || exit 3
seen=0
while true; do
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  if grep -q '^Traceback' "$run.log"; then exit 5; fi
  n=$(grep -c '^DONE ' "$run.log" || :)
  if (( n>=seen+3 ));then
    bash cpu.sh polish_batch.py partial >"polish_$n.log" 2>&1
    seen=$n
  fi
  if [[ -f "$run/SHA256SUMS" ]] && grep -q '^COMPLETE 15' "$run.log"; then break; fi
  sleep 6
done
bash cpu.sh polish_batch.py final > polish_final.log 2>&1
bash cpu.sh polish_batch.py repeat >repeat.log 2>&1
test "$(grep -c 'exact' repeat.log)" == 21
bash cpu.sh verify_xray.py "$run" |tee verify.log
sha256sum matrix.tsv decisions.tsv poses/*/*/*/* >poses.sha256
sha256sum --quiet -c poses.sha256
echo "All confirm CPU checks complete."
