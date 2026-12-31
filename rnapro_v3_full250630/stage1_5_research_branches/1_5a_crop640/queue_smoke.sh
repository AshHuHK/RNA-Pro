#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
. ./runenv.sh
test -f runs/probes_a/setup.json
while ! test -f logs/probes_a.exit; do sleep 5; done
test "$(cat logs/probes_a.exit)" = 0
test -f runs/probes_a/resume.json
test -f runs/probes_a/done.json
sleep 1
"$PY" -B summarize.py --partial
bash launch.sh smoke512_a --mode smoke --window 512
bash launch.sh smoke640_a --mode smoke --window 640
"$PY" -B summarize.py
