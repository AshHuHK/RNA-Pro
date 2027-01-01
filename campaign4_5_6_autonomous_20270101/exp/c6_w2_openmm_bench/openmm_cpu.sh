#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
test ! -e "$here/../../STOP" && test ! -e "$here/../../PAUSE" || exit 3
envdir=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/boltz_design
export TMPDIR="${OPENMM_RUNTIME:-$here/runtime}"
export HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES='' OPENMM_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENMM_PLUGIN_DIR="$TMPDIR/plugins"
plugin="$envdir/lib/python3.10/site-packages/OpenMM.libs/lib/plugins/libOpenMMCPU.so"
mkdir -p "$OPENMM_PLUGIN_DIR"
test -f "$OPENMM_PLUGIN_DIR/libOpenMMCPU.so" || ln -s "$plugin" "$OPENMM_PLUGIN_DIR/libOpenMMCPU.so" || test -f "$OPENMM_PLUGIN_DIR/libOpenMMCPU.so"
test "$(readlink -f "$OPENMM_PLUGIN_DIR/libOpenMMCPU.so")" = "$plugin"
unset PYTHONPATH
exec "$envdir/bin/python" -B -u "$here/minimize.py" "$@"
