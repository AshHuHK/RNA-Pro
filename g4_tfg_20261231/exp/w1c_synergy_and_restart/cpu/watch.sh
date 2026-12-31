#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
prev=0
while [[ ! -e ../../STOP && ! -e ../../PAUSE ]]; do
    n=$(python3 -B - <<'PY'
import pathlib
print(sum(1 for p in pathlib.Path('results').glob('*/*/*/SHA256SUMS') if p.stat().st_size>0))
PY
)
    if ((n>prev)); then
        sleep 1
        bash cpu/cpu.sh offline/aggregate.py
        prev=$n
        if ((n>=76)); then break; fi
    fi
    sleep 12
done
