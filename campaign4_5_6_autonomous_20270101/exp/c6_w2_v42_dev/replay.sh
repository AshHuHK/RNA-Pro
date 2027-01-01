#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -f ../../STOP && test ! -f ../../PAUSE
test ! -e repeat
sha256sum --quiet -c distribution.sha256
sha256sum --quiet -c predictions.sha256
mkdir -p runtime/installed_repeat repeat
bash cpu.sh -m zipfile -e dist/hpolish_rna-0.2.0-py3-none-any.whl runtime/installed_repeat
bash cpu.sh run.py --package runtime/installed_repeat --jobs 4 --root repeat >repeat/time.tsv
(
  cd repeat
  sha256sum --quiet -c ../predictions.sha256
)
echo 'PASS all 468 CIF/receipt pairs of files from 234 replayed predictions'
date -u
