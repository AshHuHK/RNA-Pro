#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
p=../../exp/lig_w2_ion_d2
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
sha256sum -c --quiet protocol.sha256
test -e "$p/v2d2a/SHA256SUMS"
grep -q '^COMPLETE v2d2a 18' "$p/v2d2a.log"
bash cpu.sh locks.py ion |tee ion_lock.log
(cd "$p"; python3 -B archive.py; sha256sum -c --quiet SHA256SUMS)
bash cpu.sh scoring.py >ion_scores.log 2>&1 || { tail -20 ion_scores.log;exit 1; }
tail -5 ion_scores.log
