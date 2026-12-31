export J=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17d_w14c_512_student_entry_closure
export H=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229
export ROOT=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh
export C="$H/nodeC_wave1"
export CW16="$C/c_w1_6_w14c_stage2_closure"
export P="$H/phase0_full250630"
export OLD="$H/nodeC_stage0"
export V="$H/node4090/w14b_stage2_s2fix369_2"
export D="$ROOT/group_sync_20261218/work_codex2"
export Q="$D/phase0_380"
export X="$J/src"
export PAR="$P/stage1_2gpu_official_20261230/smoke3_2gpu/smoke_ckpt_step_0002"
export PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
export PT=/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3
export PROTENIX_ROOT_DIR=/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset
export PYTHONHASHSEED=0 NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 LAYERNORM_TYPE=torch PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HOME="$J/ops/home" TMPDIR="$J/ops/tmp" TEMP="$J/ops/tmp" TMP="$J/ops/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$J/ops/cache" XDG_CONFIG_HOME="$HOME/.config" XDG_STATE_HOME="$HOME/.state" XDG_DATA_HOME="$HOME/.data"
for var in TORCH_HOME CUDA_CACHE_PATH TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR NUMBA_CACHE_DIR MPLCONFIGDIR HF_HOME; do export "$var=$J/ops/cache/$var"; done
unset PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES='' NUMPY_MADVISE_HUGEPAGE=0 PYTHONPATH="$PT:$X"
