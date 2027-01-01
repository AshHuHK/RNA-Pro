#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
D="$PWD"
mkdir -p "$D/cache" "$D/tmp"
export TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/cache" HOME="$D/cache"
export MPLCONFIGDIR="$D/cache/mpl" PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
py=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
sha256sum --quiet -c SHA256SUMS
(cd ../../../.. && sha256sum --quiet -c "$D/w0_inputs.sha256")
PYTHONPATH="$D/../pkg_hpolish_rna" "$py" -B "$D/../pkg_hpolish_rna/tests/test_cif_io.py" -v
"$py" -B "$D/writer_smoke.py" | cmp - "$D/writer.log"
"$py" -B "$D/w0_roundtrip.py" | cmp - "$D/roundtrip.log"
cat "$D/writer.log" "$D/roundtrip.log"
