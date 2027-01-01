#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
exec bash cpu.sh "$@"
