#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHON=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
test ! -f SHA256SUMS && test ! -f matrix.tsv
until grep -q '^COMPLETE v2 28' gpuv2a.log; do
  if grep -q '^Traceback' gpuv2a.log; then exit 2; fi
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  sleep 5
done
bash cpu.sh rank.py gpuv1b gpuv2a |tee rank.log
sha256sum matrix.tsv rank.py >rank.sha256
bash writercheck/run.sh >writercheck.log 2>&1
(cd writercheck && sha256sum --quiet -c outputs.sha256 && sha256sum --quiet -c inputs.sha256)
until [[ -f cli/summary.json ]]; do
  test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
  sleep 5
done
bash check/run.sh --full >check.log 2>&1
echo 'PASS full CPU checks'
