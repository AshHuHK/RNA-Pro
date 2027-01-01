#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
run=${1:?pass GPU run identifier}
test ! -e SHA256SUMS
while ! grep -q '^COMPLETE 12' "$run.log"; do
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  if grep -q '^Traceback' "$run.log"; then exit 5; fi
  sleep 6
done
bash cpu.sh polish_batch.py |tee polish.log
bash cpu.sh repeat_blind.py all |tee repeat.log
test "$(wc -l < repeat.log)" == 12
bash cpu.sh verify_confirm.py "$run" |tee verify.log
sha256sum matrix.tsv decisions.tsv poses/*/*/*/*/* >poses.sha256
sha256sum --quiet -c poses.sha256
echo "All confirm CPU checks complete."
