#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e SHA256SUMS && test ! -e ../../STOP && test ! -e ../../PAUSE || exit 3
bash cpu.sh reeval.py complete >complete.log 2>&1
bash cpu.sh audit_pose.py |tee audit.log
bash cpu.sh comparison.py |tee compare.log
bash cpu.sh peer.py |tee peer.log
