#!/usr/bin/env bash
set -euo pipefail
umask 027
cd -- "$(dirname -- "$0")"
root="$(pwd -P)"
mkdir -p "$root/runtime"
w="$(mktemp -d "$root/runtime/verify.XXXXXXXX")"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$root" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 HOME="$w" TMPDIR="$w" XDG_CACHE_HOME="$w" MPLCONFIGDIR="$w"
export TORCH_HOME="$w" NUMBA_CACHE_DIR="$w" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
for mode in normal optimized; do
  flags=(-B -u)
  [[ "$mode" == normal ]] || flags=(-O -B -u)
  "$PY" "${flags[@]}" -c "from preflight import verify_357; verify_357()"
  "$PY" "${flags[@]}" tests/test_advanced_cpu.py
  "$PY" "${flags[@]}" tests/test_virtual_cpu.py
  "$PY" "${flags[@]}" tests/test_v4_cpu.py
  "$PY" "${flags[@]}" tests/gloo_cpu.py
  "$PY" "${flags[@]}" tests/real_cpu.py
  "$PY" "${flags[@]}" tests/prefetch_cpu.py
done
for kind in unit crops real gloo prefetch sites four_real advanced virtual; do
  cmp "reports/${kind}_0.json" "reports/${kind}_1.json"
done
bash -n launch_v4.sh
sha256sum -c SHA256SUMS
