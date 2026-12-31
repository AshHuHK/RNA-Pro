#!/usr/bin/env bash
# ==============================================================================
# RNA-Pro V3 (<= 2025-06-30) Stage 1 FULL 3,500-Step Single-Node 4x H800 Launcher
# ------------------------------------------------------------------------------
# Authoritative Master Plan : RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md (af3a92a6...)
# Execution Layout          : B371_STEP_PARITY_AUX_V1 (4x H800 exact equivalent to 2x H800)
# Input Tape                : freeze02_3500 (35949c1d..., ZERO modification)
# OOF 2D Priors             : oof_v4_bindings_6107.json (687a3524..., 4-fold 0/0/0/0 MSA)
# RNA MSA Index             : rna_msa_sequence357.json (ad03e18c...)
#
# Fail-Closed Phases (audited per Codex #2 §371 & §373):
#   Phase 0 : Strict preflight (Python -O guard, 4 distinct real H800 UUIDs, NCCL 4-GPU
#             all-reduce, shared SSD >=200 GiB, actual Master Plan/OOF/Ledger/MSA/freeze02/
#             package SHA256SUMS, guard367_4gpu)
#   Phase 1 : Isolated 4x H800 --parity_smoke 3 + prefixcheck351_4gpu + verify363_4gpu
#             + guard357_4gpu + guard367_4gpu (64-hex live/EMA & full_input) + archive373.py
#   Phase 2 : Fresh Stage 1 Segment 1 (Steps 1..2,500) + immutable 7-file snapshot (SNAP_PIN)
#             + prefixcheck351_4gpu + verify363_4gpu + guard367_4gpu + archive373.py (all 10 ckpts)
#   Phase 3 : Automatic --resume ckpt_step_2500 -> Segment 2 (Steps 2,501..3,500, EMA@3500)
#             + prefixcheck351_4gpu + verify363_4gpu + guard367_4gpu + archive373.py (all 14 ckpts
#             & 3 immutable Seg-1 prefixes) -> atomic STAGE1_VERIFIED_COMPLETE.json
#   Phase 4 : Default clean exit (ENABLE_STAGE15_WAIT=0). Optional opt-in bounded idle hold
#             (ENABLE_STAGE15_WAIT=1) NEVER sources/evals shared-disk scripts (REVIEW371 §6).
# ==============================================================================
set -Eeuo pipefail
PARENT_PID="$$"

# ---- 0. Explicit Single-Node 1x4 Topology, Anti-Nesting & Canonical Param Guards ----
TOPOLOGY="${TOPOLOGY:-1x4}"
if [[ "${TOPOLOGY}" != "1x4" ]]; then
  echo "[FATAL] This launcher enforces explicit single-node TOPOLOGY=1x4 (got '${TOPOLOGY}')." >&2
  exit 1
fi
if [[ -n "${RANK:-}" || -n "${LOCAL_RANK:-}" || -n "${WORLD_SIZE:-}" ]]; then
  echo "[FATAL] Detected nested distributed env (RANK=${RANK:-}, LOCAL_RANK=${LOCAL_RANK:-}, WORLD_SIZE=${WORLD_SIZE:-}). Launch one unranked parent script per 4-GPU node." >&2
  exit 1
fi
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then
  echo "[FATAL] PYTHONOPTIMIZE must be unset/empty (python -O is forbidden)." >&2
  exit 1
fi

# ---- 1. Activate Approved Conda Environment & Deterministic Runtime ----
# Matches Wapor-ash/protenix_v2 remote_scripts cluster conventions:
#   - `set +u` around conda activation hooks, then re-enable `set -u`
#   - Support both shared anaconda3 and /opt/conda, activating the EXACT protenix env path
#   - Enable PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True against fragmentation
CONDA_ENV_PATH="/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix"
CONDA_SH=""
for _c in \
  "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/etc/profile.d/conda.sh" \
  "/opt/conda/etc/profile.d/conda.sh"; do
  if [[ -f "${_c}" ]]; then
    CONDA_SH="${_c}"
    break
  fi
done
if [[ -z "${CONDA_SH}" ]]; then
  echo "[FATAL] Missing conda.sh in shared anaconda3 and /opt/conda" >&2
  exit 1
fi
set +u
# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV_PATH}"
set -u

PYTHON_BIN="${CONDA_ENV_PATH}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[FATAL] Missing approved python binary: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ "$(command -v python)" != "${PYTHON_BIN}" ]]; then
  echo "[FATAL] Activated python mismatch: got $(command -v python), expected ${PYTHON_BIN}" >&2
  exit 1
fi

export PROTENIX_ROOT_DIR="/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONHASHSEED=0
export NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LAYERNORM_TYPE=torch
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export WORKERS_PER_RANK="${WORKERS_PER_RANK:-3}"

# ---- 2. Pinned Immutable Paths & External SHA-256 Digests ----
HUB="/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229"
P0="${HUB}/phase0_full250630"
PKG="${P0}/stage1_4gpu_v371"
FREEZE02="/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_362/freeze02_3500"
OOF_JSON="${P0}/rfm_v4_oof_export/oof_v4_bindings_6107.json"
LEDGER_JSON="${P0}/rfm_v4_teachers_ledger.json"
MASTER_PLAN_MD="${P0}/RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md"
RNA_MSA_JSON="${P0}/stage0_shards/rna_msa_sequence357.json"
RNET2_OLD="${HUB}/nodeA/rnet2_cache_w0_46"
RNET2_DELTA="${P0}/rnet2_v4_union744"

PIN_OOF_SHA="687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7"
PIN_LEDGER_SHA="40496bb6a6ff31ec167398e8d2d2761fc2c0667d504e3072331f9ae247bc7140"
PIN_MASTER_PLAN_SHA="af3a92a6780a6e373664cc54887f41a0de0d595a2e71478a1f8dab8a0a16fd7c"
PIN_MSA_SHA="ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
PIN_TAPE_SHA="ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda"
PIN_FREEZE_SHA="d424355511fbed4d8e4e2f4a6ed681c116300cfd772ce74103cbb7ed591bb8c4"

ARM="${ARM:-RNAPRO_V3_STAGE1_3500_4GPU_B371}"
RUN_ID="${RUN_ID:-stage1_4xh800_$(date -u +%Y%m%dT%H%M%SZ)_${PARENT_PID}}"
RUN_ROOT="${RUN_ROOT:-${HUB}/runs_stage1_4xh800/${RUN_ID}}"
ENABLE_STAGE15_WAIT="${ENABLE_STAGE15_WAIT:-0}"
STAGE15_WAIT_MAX_HOURS="${STAGE15_WAIT_MAX_HOURS:-12}"
EXPECTED_PKG_SUMS_SHA="${EXPECTED_PKG_SUMS_SHA:-}"
EXPECTED_BAN_FUTURE_SHA="${EXPECTED_BAN_FUTURE_SHA:-}"

# Validate canonical identifiers & wait settings before creating any directory
if [[ ! "${ARM}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
  echo "[FATAL] Invalid canonical ARM='${ARM}'" >&2
  exit 1
fi
if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
  echo "[FATAL] Invalid canonical RUN_ID='${RUN_ID}'" >&2
  exit 1
fi
if [[ -z "${RUN_ROOT}" || "${RUN_ROOT}" != /* || "${RUN_ROOT}" == *".."* ]]; then
  echo "[FATAL] RUN_ROOT must be an absolute normalized path without '..': '${RUN_ROOT}'" >&2
  exit 1
fi
if [[ "${ENABLE_STAGE15_WAIT}" != "0" && "${ENABLE_STAGE15_WAIT}" != "1" ]]; then
  echo "[FATAL] ENABLE_STAGE15_WAIT must be 0 or 1 (got '${ENABLE_STAGE15_WAIT}')" >&2
  exit 1
fi
if [[ ! "${STAGE15_WAIT_MAX_HOURS}" =~ ^[1-9][0-9]{0,2}$ ]]; then
  echo "[FATAL] STAGE15_WAIT_MAX_HOURS must be a positive integer 1..999 (got '${STAGE15_WAIT_MAX_HOURS}')" >&2
  exit 1
fi
if [[ ! "${WORKERS_PER_RANK}" =~ ^[1-9][0-9]{0,1}$ ]]; then
  echo "[FATAL] WORKERS_PER_RANK must be a positive integer (got '${WORKERS_PER_RANK}')" >&2
  exit 1
fi
if [[ ! "${EXPECTED_PKG_SUMS_SHA}" =~ ^[a-f0-9]{64}$ ]]; then
  echo "[FATAL] EXPECTED_PKG_SUMS_SHA must be supplied externally as a 64-hex SHA-256 of stage1_4gpu_v371/SHA256SUMS (no self-reference)." >&2
  exit 1
fi
if [[ ! "${EXPECTED_BAN_FUTURE_SHA}" =~ ^[a-f0-9]{64}$ ]]; then
  echo "[FATAL] EXPECTED_BAN_FUTURE_SHA must be supplied externally as a 64-hex SHA-256 from the authorized channel (no self-comparison)." >&2
  exit 1
fi

# Exclusive creation of brand-new RUN_ROOT (refuse overwriting any existing run!)
mkdir -p "$(dirname "${RUN_ROOT}")"
if ! mkdir "${RUN_ROOT}" 2>/dev/null; then
  echo "[FATAL] RUN_ROOT already exists: ${RUN_ROOT}. Never overwrite an existing run directory." >&2
  exit 1
fi
export TORCHELASTIC_ERROR_FILE="${RUN_ROOT}/torchelastic_error.json"
MASTER_LOG="${RUN_ROOT}/launcher.log"
exec > >(tee -a "${MASTER_LOG}") 2>&1

write_status() {
  local phase="$1"
  local state="$2"
  local msg="$3"
  python - "${RUN_ROOT}/launcher_status.json" "${RUN_ID}" "${ARM}" "${phase}" "${state}" "${msg}" "${PARENT_PID}" <<'PY'
import json, sys, time, os
out_p, run_id, arm, phase, state, msg, parent_pid = sys.argv[1:8]
tmp = out_p + ".tmp"
payload = {
    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "run_id": run_id,
    "arm": arm,
    "phase": phase,
    "state": state,
    "message": msg,
    "hostname": os.uname().nodename,
    "parent_pid": int(parent_pid),
}
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, out_p)
PY
}

on_error() {
  local rc=$?
  write_status "${CURRENT_PHASE:-UNKNOWN}" "FAILED" "Aborted with exit code ${rc}" || true
  echo "[FATAL] Launcher failed in phase=${CURRENT_PHASE:-UNKNOWN} with exit code ${rc}" >&2
  exit "${rc}"
}
trap on_error ERR

echo "=============================================================================="
echo "[STAGE1-4xH800] RUN_ID=${RUN_ID} | PARENT_PID=${PARENT_PID}"
echo "[STAGE1-4xH800] RUN_ROOT=${RUN_ROOT}"
echo "[STAGE1-4xH800] HOST=$(hostname) | PYTHON=$(which python)"
echo "=============================================================================="

# ---- 3. Phase 0: Hardware, NCCL, Shared SSD & Cryptographic Preflight ----
CURRENT_PHASE="PHASE0_PREFLIGHT"
write_status "${CURRENT_PHASE}" "RUNNING" "Checking 4xH800 GPUs, SSD free space, SHAs, and NCCL"

ACT_PKG_SUMS_SHA="$(sha256sum "${PKG}/SHA256SUMS" | awk '{print $1}')"
if [[ "${ACT_PKG_SUMS_SHA}" != "${EXPECTED_PKG_SUMS_SHA}" ]]; then
  echo "[FATAL] stage1_4gpu_v371/SHA256SUMS mismatch: got ${ACT_PKG_SUMS_SHA}, expected ${EXPECTED_PKG_SUMS_SHA}" >&2
  exit 1
fi
echo "[PREFLIGHT] External EXPECTED_PKG_SUMS_SHA verified: ${ACT_PKG_SUMS_SHA}"

python - "${RUN_ROOT}" "${PKG}" "${FREEZE02}" "${OOF_JSON}" "${LEDGER_JSON}" "${MASTER_PLAN_MD}" "${RNA_MSA_JSON}" \
          "${PIN_OOF_SHA}" "${PIN_LEDGER_SHA}" "${PIN_MASTER_PLAN_SHA}" "${PIN_MSA_SHA}" <<'PY'
import hashlib, json, os, re, shutil, sys
from pathlib import Path
import torch

(run_root, pkg, f02, oof_p, led_p, mp_p, msa_p, pin_oof, pin_led, pin_mp, pin_msa) = sys.argv[1:12]
UUID_RE = re.compile(r"^(GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

if not __debug__:
    raise RuntimeError("Python assertions disabled (-O)!")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available!")
n_gpu = torch.cuda.device_count()
if n_gpu != 4:
    raise RuntimeError(f"Expected exactly 4 visible GPUs for 1x4 launch, got {n_gpu}")

uuids = []
devs = []
for i in range(4):
    props = torch.cuda.get_device_properties(i)
    if "H800" not in str(props.name).upper():
        raise RuntimeError(f"GPU {i} is not an H800: {props.name!r}")
    mem_gib = props.total_memory / (1024**3)
    if mem_gib < 70.0:
        raise RuntimeError(f"GPU {i} ({props.name}) has {mem_gib:.1f} GiB < 70 GiB!")
    raw_uid = getattr(props, "uuid", None)
    if raw_uid is None:
        raise RuntimeError(f"GPU {i} missing real CUDA UUID (fallback forbidden)")
    uid = str(raw_uid).strip()
    if not UUID_RE.match(uid):
        raise RuntimeError(f"GPU {i} invalid UUID format: {uid!r}")
    uuids.append(uid)
    devs.append({"idx": i, "name": str(props.name), "mem_gib": round(mem_gib, 2), "uuid": uid})
if len(set(uuids)) != 4:
    raise RuntimeError(f"Duplicate GPU UUIDs detected: {uuids}")

free_gib = shutil.disk_usage(run_root).free / (1024**3)
if free_gib < 200.0:
    raise RuntimeError(f"Insufficient shared filesystem free space: {free_gib:.1f} GiB < 200 GiB")

for p in [
    "/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w9_rfm_v4_fold0_oof_export/oof_fold0/bindings_oof_fold0_383.json",
    "/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_stage0/rfm_v4_oof_export/fold1/bindings_oof_fold1_s0of1.json",
    "/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_stage0/rfm_v4_oof_export/fold2/bindings_oof_fold2_s0of1.json",
    "/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/phase0_full250630/rfm_v4_oof_export/fold3/bindings_oof_fold3_1907.json",
]:
    if not Path(p).is_file():
        raise RuntimeError(f"Required OOF root not visible: {p}")

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

if sha(oof_p) != pin_oof:
    raise RuntimeError("OOF 6107 SHA mismatch!")
if sha(led_p) != pin_led:
    raise RuntimeError("5-teacher ledger SHA mismatch!")
if sha(mp_p) != pin_mp:
    raise RuntimeError("Master Plan MD file SHA mismatch!")
if sha(msa_p) != pin_msa:
    raise RuntimeError("RNA MSA 357 index SHA mismatch!")

(Path(run_root) / "preflight_env.json").write_text(
    json.dumps(
        {
            "torch": torch.__version__,
            "host": os.uname().nodename,
            "gpus": devs,
            "filesystem_free_gib_note": "disk_usage reflects filesystem availability; verify per-user quota separately",
            "filesystem_free_gib": round(free_gib, 1),
            "master_plan_sha256": pin_mp,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
print(f"[PREFLIGHT] 4x H800 distinct UUIDs OK, fs_free={free_gib:.1f} GiB, MasterPlan/OOF/Ledger/MSA SHA PASS")
PY

echo "[PREFLIGHT] Verifying stage1_4gpu_v371/SHA256SUMS and freeze02_3500/SHA256SUMS..."
(cd "${PKG}" && sha256sum --strict --quiet -c SHA256SUMS)
(cd "${FREEZE02}" && sha256sum --strict --quiet -c SHA256SUMS)
echo "[PREFLIGHT] Running 4-GPU NCCL all-reduce + shared SSD probe..."
"${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --max-restarts=0 \
  "${PKG}/nccl_4gpu_probe.py" --probe-dir "${RUN_ROOT}/nccl_probe"

# Verify runtime ban_future_sha256 strictly against externally supplied EXPECTED_BAN_FUTURE_SHA (no self-comparison!)
BAN_SHA="$("${PYTHON_BIN}" - "${PKG}" "${EXPECTED_BAN_FUTURE_SHA}" <<'PY'
import sys
pkg, expected = sys.argv[1], sys.argv[2].strip()
if len(expected) != 64 or len(set(expected)) <= 1:
    raise RuntimeError("Invalid EXPECTED_BAN_FUTURE_SHA")
sys.path.insert(0, pkg)
import prefetch_worker_v3_4gpu as pw
_, ban_sha = pw.load_ban_future_250630()
if ban_sha != expected:
    raise RuntimeError(f"ban_future_sha256 mismatch: runtime={ban_sha} != expected={expected}")
print(ban_sha)
PY
)"
if [[ "${BAN_SHA}" != "${EXPECTED_BAN_FUTURE_SHA}" ]]; then
  echo "[FATAL] Verified BAN_SHA != EXPECTED_BAN_FUTURE_SHA" >&2
  exit 1
fi
readonly BAN_SHA
echo "[PREFLIGHT] Verified ban_future_sha256 strictly against external EXPECTED_BAN_FUTURE_SHA: ${BAN_SHA}"

# Safe argv JSON loader without embedding paths into Python source
load_argv_array() {
  local json_path="$1"
  local -n _target_arr="$2"
  local raw
  raw="$(python - "${json_path}" <<'PY'
import json, sys
arr = json.load(open(sys.argv[1], "r", encoding="utf-8"))
if not isinstance(arr, list) or not all(isinstance(x, str) and "\n" not in x for x in arr):
    raise ValueError("Invalid argv JSON array")
sys.stdout.write("\n".join(arr) + "\n")
PY
  )"
  mapfile -t _target_arr <<< "${raw}"
  if (( ${#_target_arr[@]} < 10 )); then
    echo "[FATAL] Failed to parse argv array from ${json_path}" >&2
    exit 1
  fi
}

build_and_check_argv() {
  local out_json="$1"
  local out_dir="$2"
  local end_step="$3"
  local parity_smoke="$4"
  local resume_dir="${5:-}"
  local resume_sha="${6:-}"
  python - "${out_json}" "${ARM}" "${out_dir}" "${FREEZE02}" "${OOF_JSON}" "${RNA_MSA_JSON}" \
            "${RNET2_OLD}" "${RNET2_DELTA}" "${WORKERS_PER_RANK}" "${RUN_ID}" \
            "${end_step}" "${parity_smoke}" "${resume_dir}" "${resume_sha}" <<'PY'
import json, sys
(out_json, arm, out_dir, f02, oof, msa, rn_old, rn_d, workers, run_id, end_step, psmoke, rdir, rsha) = sys.argv[1:15]
argv = [
    "--arm", arm,
    "--out_dir", out_dir,
    "--freeze_dir", f02,
    "--rfm_v4_bindings", oof,
    "--rna_msa_index_json", msa,
    "--rnet2_old_dir", rn_old,
    "--rnet2_delta_dir", rn_d,
    "--use_rfm", "1",
    "--use_rnet2", "1",
    "--enable_rna_msa", "1",
    "--prebuild_tbm_bridge", "1",
    "--enable_tbm", "0",
    "--w_clash", "5.0",
    "--w_bond", "0.1",
    "--w_rg", "0.1",
    "--crop_size", "512",
    "--full_max_tokens", "512",
    "--rnp_interface_safe_crop", "1",
    "--diff_bs", "8",
    "--diff_chunk", "2",
    "--lr_host", "2e-5",
    "--lr_new", "1e-4",
    "--lr_rnet2", "5e-5",
    "--lr_tbm", "1e-4",
    "--weight_decay", "1e-4",
    "--warmup_steps", "100",
    "--total_steps", "3500",
    "--max_steps_this_run", str(end_step),
    "--ema_decay", "0.995",
    "--rna_msa_drop_prob", "0.5",
    "--rfm_drop_prob", "0.25",
    "--rfm_corrupt_prob", "0.2",
    "--rnet2_drop_prob", "0.25",
    "--rnet2_max_rms_ratio", "0.25",
    "--tbm_drop_prob", "0.5",
    "--save_every", "250",
    "--workers", str(workers),
    "--seed", "20261230",
    "--deterministic", "1",
    "--parity_smoke", str(psmoke),
    "--allow_preview", "0",
    "--run_id", run_id,
]
if rdir:
    argv.extend(["--resume", rdir, "--resume_expected_sums_sha", rsha])
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(argv, f, indent=2)
    f.write("\n")
PY
  if [[ -n "${resume_sha}" ]]; then
    python "${PKG}/guard367_4gpu.py" --argv-json "${out_json}" --end "${end_step}" --arm "${ARM}" --binding-sha "${PIN_OOF_SHA}" --resume-sha "${resume_sha}"
  else
    python "${PKG}/guard367_4gpu.py" --argv-json "${out_json}" --end "${end_step}" --arm "${ARM}" --binding-sha "${PIN_OOF_SHA}"
  fi
}

# ---- 4. Phase 1: Isolated 4x H800 --parity_smoke 3 (Fail-Closed Gate) ----
CURRENT_PHASE="PHASE1_SMOKE3"
SMOKE_DIR="${RUN_ROOT}/smoke3_4gpu"
mkdir "${SMOKE_DIR}"
write_status "${CURRENT_PHASE}" "RUNNING" "Running 4xH800 --parity_smoke 3"
build_and_check_argv "${RUN_ROOT}/argv_smoke3.json" "${SMOKE_DIR}" 3 3

declare -a SMOKE_ARGS=()
load_argv_array "${RUN_ROOT}/argv_smoke3.json" SMOKE_ARGS
"${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --max-restarts=0 \
  "${PKG}/train_rnapro_v3_full250630_ddp_4gpu.py" "${SMOKE_ARGS[@]}"

echo "[PHASE1] Verifying smoke3_4gpu with prefixcheck351_4gpu + verify363_4gpu + guard357_4gpu + guard367_4gpu + archive373..."
python "${PKG}/prefixcheck351_4gpu.py" --freeze-dir "${FREEZE02}" --tape-sha256 "${PIN_TAPE_SHA}" \
  --freeze-sha256 "${PIN_FREEZE_SHA}" --through 3 --receipts "${SMOKE_DIR}/slot_receipts.jsonl"
python "${PKG}/verify363_4gpu.py" --freeze-dir "${FREEZE02}" --receipts "${SMOKE_DIR}/slot_receipts.jsonl" \
  --train-log "${SMOKE_DIR}/train_log.jsonl" --through 3
python "${PKG}/guard357_4gpu.py" --index "${RNA_MSA_JSON}" --source-map "${P0}/stage0_shards/sourcemap357.jsonl" --smoke "${SMOKE_DIR}"
python "${PKG}/guard367_4gpu.py" --run "${SMOKE_DIR}" --end 3 --arm "${ARM}" --binding-sha "${PIN_OOF_SHA}" --ban-sha "${BAN_SHA}"
python "${PKG}/archive373.py" "${SMOKE_DIR}" 3 "${RUN_ID}" > "${RUN_ROOT}/archives_smoke3.json"
write_status "${CURRENT_PHASE}" "PASS" "4xH800 parity_smoke 3, 26 receipts, 64-hex live/EMA, guard357/367, archive373 ALL PASS"

# ---- 5. Phase 2: Stage 1 Segment 1 (Steps 1..2,500) ----
CURRENT_PHASE="PHASE2_SEG1_2500"
TRAIN_DIR="${RUN_ROOT}/stage1_3500_4gpu_run"
mkdir "${TRAIN_DIR}"
write_status "${CURRENT_PHASE}" "RUNNING" "Training Stage 1 Segment 1 (Steps 1..2,500)"
build_and_check_argv "${RUN_ROOT}/argv_seg1_2500.json" "${TRAIN_DIR}" 2500 0

declare -a SEG1_ARGS=()
load_argv_array "${RUN_ROOT}/argv_seg1_2500.json" SEG1_ARGS
"${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --max-restarts=0 \
  "${PKG}/train_rnapro_v3_full250630_ddp_4gpu.py" "${SEG1_ARGS[@]}"

echo "[PHASE2] Archiving immutable 7-file Segment-1 (Step 2,500) snapshot & running external verifiers..."
SNAP1="${RUN_ROOT}/seg1_2500_snapshot"
mkdir "${SNAP1}"
cp -p "${TRAIN_DIR}/run_config.json" "${TRAIN_DIR}/train_summary.json" "${TRAIN_DIR}/train_log.jsonl" \
      "${TRAIN_DIR}/slot_receipts.jsonl" "${TRAIN_DIR}/ckpt_manifest_4gpu.jsonl" "${RUN_ROOT}/argv_seg1_2500.json" "${SNAP1}/"

python "${PKG}/prefixcheck351_4gpu.py" --freeze-dir "${FREEZE02}" --tape-sha256 "${PIN_TAPE_SHA}" \
  --freeze-sha256 "${PIN_FREEZE_SHA}" --through 2500 --receipts "${SNAP1}/slot_receipts.jsonl"
python "${PKG}/verify363_4gpu.py" --freeze-dir "${FREEZE02}" --receipts "${SNAP1}/slot_receipts.jsonl" \
  --train-log "${SNAP1}/train_log.jsonl" --through 2500
python "${PKG}/guard367_4gpu.py" --run "${TRAIN_DIR}" --end 2500 --arm "${ARM}" --binding-sha "${PIN_OOF_SHA}" --ban-sha "${BAN_SHA}"

CK2500="${TRAIN_DIR}/ckpt_step_2500"
(cd "${CK2500}" && sha256sum --strict --quiet -c SHA256SUMS)
RESUME_SUMS_SHA="$(sha256sum "${CK2500}/SHA256SUMS" | awk '{print $1}')"
printf '%s\n' "${RESUME_SUMS_SHA}" > "${SNAP1}/ckpt_step_2500_sums.sha256"
(cd "${SNAP1}" && sha256sum run_config.json train_summary.json train_log.jsonl slot_receipts.jsonl ckpt_manifest_4gpu.jsonl argv_seg1_2500.json ckpt_step_2500_sums.sha256 > SHA256SUMS)

SNAP_PIN="$(sha256sum "${SNAP1}/SHA256SUMS" | awk '{print $1}')"
readonly SNAP_PIN RESUME_SUMS_SHA

python "${PKG}/archive373.py" "${TRAIN_DIR}" 2500 "${RUN_ID}" --snapshot "${SNAP1}" --pin "${SNAP_PIN}" > "${RUN_ROOT}/archives2500.json"
python - "${RUN_ROOT}/archives2500.json" "${RESUME_SUMS_SHA}" "${SNAP_PIN}" <<'PY'
import json, sys
a = json.load(open(sys.argv[1], "r", encoding="utf-8"))
if a["sha256sums_sha256"] != sys.argv[2] or a["snapshot_sha256"] != sys.argv[3]:
    raise RuntimeError(f"archives2500 mismatch: {a}")
print(f"[PHASE2 VERIFIED] 10 ckpts + 21,874 receipts + SNAP_PIN={sys.argv[3]} + RESUME_SUMS_SHA={sys.argv[2]}")
PY
write_status "${CURRENT_PHASE}" "PASS" "Segment 1 (Steps 1..2,500) verified; RESUME_SUMS_SHA=${RESUME_SUMS_SHA}"

# ---- 6. Phase 3: Stage 1 Segment 2 (Steps 2,501..3,500, EMA@3500) ----
CURRENT_PHASE="PHASE3_SEG2_3500"
write_status "${CURRENT_PHASE}" "RUNNING" "Resuming ckpt_step_2500 -> Steps 2,501..3,500"
build_and_check_argv "${RUN_ROOT}/argv_seg2_3500.json" "${TRAIN_DIR}" 3500 0 "${CK2500}" "${RESUME_SUMS_SHA}"

declare -a SEG2_ARGS=()
load_argv_array "${RUN_ROOT}/argv_seg2_3500.json" SEG2_ARGS
"${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 --max-restarts=0 \
  "${PKG}/train_rnapro_v3_full250630_ddp_4gpu.py" "${SEG2_ARGS[@]}"

echo "[PHASE3] Verifying full 3,500-step Stage 1 completion, 30,624 receipts, all 14 checkpoints & 3 Seg-1 prefixes..."
python "${PKG}/prefixcheck351_4gpu.py" --freeze-dir "${FREEZE02}" --tape-sha256 "${PIN_TAPE_SHA}" \
  --freeze-sha256 "${PIN_FREEZE_SHA}" --through 3500 --receipts "${TRAIN_DIR}/slot_receipts.jsonl"
python "${PKG}/verify363_4gpu.py" --freeze-dir "${FREEZE02}" --receipts "${TRAIN_DIR}/slot_receipts.jsonl" \
  --train-log "${TRAIN_DIR}/train_log.jsonl" --through 3500
python "${PKG}/guard367_4gpu.py" --run "${TRAIN_DIR}" --end 3500 --arm "${ARM}" --binding-sha "${PIN_OOF_SHA}" --ban-sha "${BAN_SHA}"
python "${PKG}/archive373.py" "${TRAIN_DIR}" 3500 "${RUN_ID}" --snapshot "${SNAP1}" --pin "${SNAP_PIN}" > "${RUN_ROOT}/archives3500.json"

EMA3500_SHA="$(python - "${RUN_ROOT}/archives3500.json" "${RUN_ROOT}/STAGE1_VERIFIED_COMPLETE.json" "${RUN_ID}" "${ARM}" "${TRAIN_DIR}" "${RESUME_SUMS_SHA}" "${SNAP_PIN}" <<'PY'
import json, os, sys, time
arch_p, out_p, run_id, arm, tdir, r2500, snap_pin = sys.argv[1:8]
a = json.load(open(arch_p, "r", encoding="utf-8"))
if len(a["steps"]) != 14 or a["steps"][-1] != 3500 or a["snapshot_sha256"] != snap_pin:
    raise RuntimeError(f"Unexpected archives3500 output: {a}")
payload = {
    "status": "STAGE1_VERIFIED_STAGE15_PENDING",
    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "run_id": run_id,
    "arm": arm,
    "world_size": 4,
    "mapping_version": "B371_STEP_PARITY_AUX_V1",
    "train_dir": tdir,
    "seg1_snapshot_sums_sha256": snap_pin,
    "ckpt_step_2500_sums_sha256": r2500,
    "ckpt_step_3500_sums_sha256": a["sha256sums_sha256"],
    "ema_eval_3500_path": f"{tdir}/ckpt_step_3500/ema_eval.pt",
    "ema_eval_3500_sha256": a["ema_sha256"],
    "receipts_verified": 30624,
    "checkpoints_verified": 14,
}
tmp = out_p + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, out_p)
print(a["ema_sha256"])
PY
)"
write_status "PHASE3_SEG2_3500" "PASS" "STAGE1_VERIFIED_STAGE15_PENDING | EMA@3500=${EMA3500_SHA}"

# ---- 7. Phase 4: Clean Exit (default) or Bounded Idle Hold (opt-in, NEVER evals shared scripts) ----
if [[ "${ENABLE_STAGE15_WAIT}" == "1" ]]; then
  CURRENT_PHASE="PHASE4_BOUNDED_IDLE_WAIT"
  max_sec=$(( STAGE15_WAIT_MAX_HOURS * 3600 ))
  waited=0
  echo "[PHASE4] Stage 1 100% VERIFIED. Holding 4xH800 reservation idle (0 GPU use, max ${STAGE15_WAIT_MAX_HOURS}h) per ENABLE_STAGE15_WAIT=1."
  echo "[PHASE4] Security policy (REVIEW371 §6): this script NEVER sources/evals shared-disk scripts. Attach interactively or touch ${RUN_ROOT}/RELEASE_NODE.flag to release."
  while (( waited < max_sec )); do
    if [[ -f "${RUN_ROOT}/RELEASE_NODE.flag" ]]; then
      echo "[PHASE4] RELEASE_NODE.flag detected; exiting cleanly."
      write_status "${CURRENT_PHASE}" "RELEASED" "STAGE1_VERIFIED_STAGE15_PENDING | Released by user flag"
      exit 0
    fi
    rem_min=$(( (max_sec - waited) / 60 ))
    write_status "${CURRENT_PHASE}" "WAITING" "STAGE1_VERIFIED_STAGE15_PENDING | remaining_min=${rem_min}"
    sleep 60
    waited=$(( waited + 60 ))
  done
  echo "[PHASE4] Bounded wait expired (${STAGE15_WAIT_MAX_HOURS}h). Exiting cleanly with STAGE1_VERIFIED_STAGE15_PENDING."
  write_status "${CURRENT_PHASE}" "TIMEOUT_CLEAN" "STAGE1_VERIFIED_STAGE15_PENDING"
fi

echo "=============================================================================="
echo "[COMPLETE] STAGE1_VERIFIED_STAGE15_PENDING"
echo "[COMPLETE] EMA@3500 : ${TRAIN_DIR}/ckpt_step_3500/ema_eval.pt"
echo "[COMPLETE] SHA-256  : ${EMA3500_SHA}"
echo "=============================================================================="
