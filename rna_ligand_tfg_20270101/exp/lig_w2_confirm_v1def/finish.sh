#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
sha256sum -c --quiet release.sha256
for part in pin upstream polish;do sha256sum -c --quiet "$part".sha256;done
(cd ../../audits/lig_w2_audit; bash cpu.sh locks.py v1def)
bash cpu.sh polish_batch.py |tee polish.log
bash cpu.sh repeat_blind.py |tee exact.log
test "$(grep -c 'exact' exact.log)" == 12
python3 -B archive.py
sha256sum -c --quiet SHA256SUMS
