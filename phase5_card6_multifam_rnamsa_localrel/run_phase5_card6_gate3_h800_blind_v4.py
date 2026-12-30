#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 3 `v4` — Bit-Exact FP32 Memory-Closure H800 80GB Blind `2 × 2` Factorial Engine
(Minimal strictly bit-exact FP32 memory-management closure over Codex #1 §286 CONVERGED `v3` `2acaf559`;
retains `v1` `d5d0066d`, `v2` `7d36483e`, `v3` `2acaf559`, and Attempt #1 `live_gate3b_c6_1_blind_v3_out/`
T01..T05 + FAILED_T06_v3.json untouched forever.)

Exact 4-point bit-exact FP32 memory closure over `v3` (`2acaf559`):
  A. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (allocator fragmentation elimination, zero math change);
  B. `chunk_size = 32 if n_tok > 1500 else (128 if n_tok > 700 else None)` (proven `torch.equal == True`,
     `max_abs = 0.0` in deterministic FP32; leaves `<= 1500` including `T09=361` identical to `v3`);
  C. Scoped context-managed `Transition.forward` inference chunking (`chunk_num = 16` for >2M rows,
     `8` for >1M rows or size>=3200, else `1`; zero edits to `/Protenix/`, proven `torch.equal == True`,
     `max_abs = 0.0` in deterministic FP32; `T09` 361x361=130k rows remains `chunk_num=1`);
  D. Early Python ref-release `del z_pre, z_post` per recycle and `del z_init, s_init` after recycle loop
     before diffusion/confidence head (zero math change).

Original `v3` header: (Closing 100% of
Codex #1 §284.2 #1–#2; retains frozen `v1` `d5d0066d` and `v2` `7d36483e` untouched).

Narrow Closures over `v2` (`7d36483e`):
  1. Single-Target E6 Failure/Shape/Missing-Score/Pool-Crash Routing (§284.2 #1):
     - Introduces `TargetStageFailure` (non-integrity execution fault) vs `IntegrityHardAbortError`
       (cryptographic/RNG/inactive-parity breach, always hard-abort);
     - In `run_single_target_4arm_blind`, validates every group's RAW coordinates & confidence container:
       * Proven slot-indexed dict (`{slot_idx: arr}`) preserves exact original indices `0..4` (NEVER re-indexes!);
       * Tensor/ndarray with `shape[0] != 5` (e.g., `(4,4)` or `(0,0)` with no proven slot indices) NEVER
         guesses slots or hits `IndexError`: raises `TargetStageFailure(stage="RAW_SHAPE_CONTRACT")`,
         preserves completed groups, writes sanitized `FAILED_{tid}_v3.json`, writes ZERO `COMMIT_{tid}.json`;
       * Valid 5-slot coordinates with short/missing confidence (e.g., `(5, 4)` -> slot 4 lacks score)
         preserves ALL 5 valid RAW geometries and sets missing slot `raw_rank_score=None`, cleanly triggering
         E6 `FEASIBLE_RANK_SCORE_NONFINITE` (zero `IndexError`!);
     - Wraps RAW `verify_full_complex_geometry_v3_fp64` inside `try/except` in single-slot worker AND wraps
       `ProcessPoolExecutor` in `try/except` -> pool crash (`BrokenProcessPool`) raises
       `TargetStageFailure(stage="LREL_POOL_CRASH")`, preserving already-frozen RAW snapshot on disk and
       writing sanitized `FAILED_{tid}_v3.json` (zero `COMMIT_{tid}.json`!).
  2. Mandatory Strict `T09` Pilot Binding & Complete Deterministic Projection (§284.2 #2):
     - `--run_full_c6_1_blind` REQUIRES `--bind_pilot_receipt <path>` AND `--expected_pilot_receipt_sha256 <64hex>`
       AND enforces `expected_pilot_target_id == "T09"` BEFORE loading blind bundle or model weights:
       verifies external file SHA, `schema`, `PARITY_PILOT_V3_PASS`, `all_8_tensors_raw_bytes_sha_identical_run1_vs_run2`,
       `run1_anchor_equals_run2_anchor`, inner/outer `T09` ID match, non-null `pilot_anchor`, and pinned manifest/
       checkpoint/LocalRel/selection/engine SHAs; master blind lock publish hard-asserts `pilot_binding_verified is True`;
     - `_extract_pilot_anchor_v3` includes ALL deterministic per-slot confidences (`raw_confidence`, `raw_rank_score`,
       `raw_exec_ok`, `lrel_exec_ok`, `raw_geom`, `lrel_geom`), set `seed`, `pre/post_{cpu,cuda,np}_rng_sha256`,
       and manifest/version/checkpoint/engine anchors; fixes Run #1 `pilot_anchor` + `pilot_anchor_sha256` FIRST
       before Run #2 replay!

Modes:
  - `--cpu_unit_test --out_dir <empty_dir>` (STRICTLY OFFLINE, `CUDA_VISIBLE_DEVICES=""`, zero GPU!)
  - `--parity_pilot_h800 --target_id T09 --out_dir <empty_dir>` (2× H800 raw-byte parity + complete anchor!)
  - `--run_full_c6_1_blind --bind_pilot_receipt <json> --expected_pilot_receipt_sha256 <64hex> --out_dir <empty_dir>`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import copy
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch
import urllib.request

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ["PROTENIX_ROOT_DIR"] = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root"
)


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE3_H800_V3")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE3_H800_V3")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import logging
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

PINNED_BASE_CKPT = PROTENIX_ROOT / "checkpoint" / "protenix-v2.pt"
PINNED_BASE_CKPT_SHA = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"
PINNED_GATE0_V3_PY = CARD6_DIR / "test_phase5_card6_gate0_contracts_and_localrel_v3.py"
PINNED_GATE0_V3_SHA = "0a5247a7e3550f85ea8f210ba0e85cc67068e0a015ebe3db4129dd407388b99b"
PINNED_SEL_V4_PY = CARD6_DIR / "test_phase5_card6_gate0_selection_patch_v1.py"
PINNED_SEL_V4_SHA = "0aa044202d47ff9a0d2b94d2a40d3515aa2604d7b5952dc7ebfe06511ede24e6"
PINNED_STEP2B_V2_PY = CARD6_DIR / "run_phase5_card6_gate2_step2b_rna_msa_and_tensor_audit_v2.py"
PINNED_STEP2B_V2_SHA = "97f12ad354cc43d888eb5d9f82a2a619a9f7ce8efc0484a733abb67689ffa5a0"
PINNED_DELIVERY_MANIFEST = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
PINNED_DELIVERY_MANIFEST_SHA = "b05392b5c911ee81860fbc09bc996291706e6c4348d3d042c02c33012b341370"

LOCKED_TRUNK_SEED = 20261230
LOCKED_SET_SEEDS: Dict[str, int] = {"u": 101, "v": 202}
LOCKED_EXPECTED_MSA_CUTOFF = 16384
LOCKED_SETS_2: Tuple[str, ...] = ("u", "v")
LOCKED_MAX_TOKENS = 2000
LOCKED_PILOT_TARGET_ID = "T09"
_RE_SHA64 = re.compile(r"^[0-9a-f]{64}$")

MODEL_ENTRY_NON_MSA_KEYS = (
    "token_index", "residue_index", "asym_id", "entity_id", "sym_id", "restype", "token_bonds",
    "ref_pos", "ref_mask", "ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid",
    "has_frame", "frame_atom_index", "atom_to_token_idx", "atom_to_tokatom_idx",
    "is_protein", "is_ligand", "is_dna", "is_rna", "mol_id",
    "pae_rep_atom_mask", "plddt_m_rep_atom_mask", "distogram_rep_atom_mask",
    "template_restype", "template_all_atom_mask", "template_all_atom_positions",
)
MODEL_ENTRY_MSA_KEYS = ("msa", "deletion_value", "has_deletion", "profile", "deletion_mean")
MODEL_ENTRY_ALL_KEYS = MODEL_ENTRY_NON_MSA_KEYS + MODEL_ENTRY_MSA_KEYS

_AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


class IntegrityHardAbortError(RuntimeError):
    """Cryptographic, RNG parity, or PROVEN_INACTIVE integrity breach — ALWAYS hard-aborts."""


class TargetStageFailure(RuntimeError):
    """Non-integrity runtime/shape/pool failure — writes sanitized `FAILED_{tid}_v3.json` & preserves frozen RAW."""

    def __init__(self, *, stage: str, reason: str, completed_groups: List[str], completed_slots_by_group: Dict[str, List[int]]) -> None:
        super().__init__(f"{stage}:{reason}")
        self.stage = stage
        self.reason = reason
        self.completed_groups = list(completed_groups)
        self.completed_slots_by_group = {k: list(v) for k, v in completed_slots_by_group.items()}


# =============================================================================
# 1. STRICT RFC 8259 JSON, RAW-BYTE HASHING, DETERMINISM & MODULE LOADERS
# =============================================================================
def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_CONSTANT_{token}")


def json_dumps_strict(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def json_loads_strict(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_nonstandard_json_constant)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def sha256_np_rng_state() -> str:
    st = np.random.get_state()
    h = hashlib.sha256()
    h.update(str(st[0]).encode("utf-8"))
    h.update(np.ascontiguousarray(st[1], dtype=np.uint32).tobytes())
    h.update(f"|{int(st[2])}|{int(st[3])}|{float(st[4]).hex()}".encode("utf-8"))
    return h.hexdigest()


def safe_finite_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fsync_dir(d: Path) -> None:
    dfd = os.open(str(d), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f"ERR_OUTPUT_ALREADY_EXISTS_{dst.name}")
    payload = json_dumps_strict(obj).encode("utf-8")
    json_loads_strict(payload.decode("utf-8"))
    exp_sha = sha256_bytes(payload)
    fd, tmp_s = tempfile.mkstemp(prefix=".tmp_c6g3v3_", dir=str(dst.parent))
    tmp_p = Path(tmp_s)
    linked = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload); f.flush(); os.fsync(f.fileno())
        os.link(tmp_p, dst)
        linked = True
        _fsync_dir(dst.parent)
        if sha256_file(dst) != exp_sha:
            raise RuntimeError("ERR_ATOMIC_JSON_SHA_MISMATCH")
        return exp_sha
    except Exception:
        if linked:
            dst.unlink(missing_ok=True)
        raise
    finally:
        tmp_p.unlink(missing_ok=True)


def load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    if sha256_file(p) != exp_sha.lower():
        raise IntegrityHardAbortError(f"ERR_PINNED_MOD_SHA_MISMATCH_{name}")
    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        spec = importlib.util.spec_from_file_location(name, str(p))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"ERR_MOD_SPEC_{name}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd


def lock_fp32_deterministic_gpu() -> None:
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_autocast_enabled()
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert torch.backends.cuda.math_sdp_enabled() and not (
        torch.backends.cuda.flash_sdp_enabled()
        or torch.backends.cuda.mem_efficient_sdp_enabled()
        or torch.backends.cuda.cudnn_sdp_enabled()
    )


def check_vram(max_reserved_gib: float = 70.0) -> Dict[str, float]:
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info()
    res_b = torch.cuda.memory_reserved()
    peak_b = torch.cuda.max_memory_reserved()
    info = {
        "reserved_gib": round(res_b / (1024 ** 3), 3),
        "peak_reserved_gib": round(peak_b / (1024 ** 3), 3),
        "free_gib": round(free_b / (1024 ** 3), 3),
        "total_gib": round(total_b / (1024 ** 3), 3),
    }
    if info["peak_reserved_gib"] > max_reserved_gib:
        raise RuntimeError(f"ERR_VRAM_CAP_EXCEEDED_{info}")
    return info


def deep_update(d: Dict[str, Any], u: Mapping[str, Any]) -> Dict[str, Any]:
    for k, v in u.items():
        if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
            deep_update(d[k], v)
        else:
            d[k] = copy.deepcopy(v)
    return d


# =============================================================================
# 2. BLIND DELIVERY MANIFEST LOADING & 33-KEY + 5-SLICE + TOPOLOGY VERIFICATION
# =============================================================================
def load_blind_delivery_bundle(
    manifest_path: Path = PINNED_DELIVERY_MANIFEST,
    expected_manifest_sha: str = PINNED_DELIVERY_MANIFEST_SHA,
) -> Dict[str, Any]:
    if sha256_file(manifest_path) != expected_manifest_sha.lower():
        raise IntegrityHardAbortError("ERR_DELIVERY_MANIFEST_SHA_MISMATCH")
    man = json_loads_strict(manifest_path.read_text(encoding="utf-8"))
    if man.get("contains_source_pdb_ids_or_dates_or_clusters") is not False:
        raise IntegrityHardAbortError("ERR_DELIVERY_MANIFEST_NOT_BLIND")
    by_role: Dict[str, Path] = {}
    for item in man["blind_files_allowlist"]:
        fp = Path(item["path"])
        if (not fp.is_file()) or sha256_file(fp) != item["sha256"]:
            raise IntegrityHardAbortError(f"ERR_ALLOWLIST_FILE_SHA_MISMATCH_{item['role']}")
        by_role[item["role"]] = fp

    mv = json_loads_strict(by_role["blind_model_view"].read_text(encoding="utf-8"))
    prot_idx = json_loads_strict(by_role["blind_prot_msa_index"].read_text(encoding="utf-8"))
    s2b_aud = json_loads_strict(by_role["blind_step2b_rna_msa_and_tensor_audit"].read_text(encoding="utf-8"))
    if mv.get("contains_source_pdb_ids_or_dates_or_clusters") is not False:
        raise IntegrityHardAbortError("ERR_BLIND_MV_NOT_BLIND")
    return {
        "manifest_sha256": expected_manifest_sha.lower(),
        "by_role": by_role, "blind_mv": mv, "prot_idx": prot_idx, "step2b_audit": s2b_aud,
        "step2b_by_tid": {t["opaque_target_id"]: t for t in s2b_aud["targets"]},
    }


def build_and_verify_target_inputs_and_topology(
    *, mtgt: Dict[str, Any], bundle: Dict[str, Any], s2b_mod: Any, lr_mod: Any,
) -> Dict[str, Any]:
    tid = mtgt["opaque_target_id"]
    s2b_rec = bundle["step2b_by_tid"][tid]
    by_role = bundle["by_role"]
    prot_idx = bundle["prot_idx"]
    s2b_aud = bundle["step2b_audit"]

    prot_paths: Dict[int, Tuple[Path, Path]] = {}
    rna_paths: Dict[int, Path] = {}
    for e in mtgt["entities"]:
        lidx = int(e["local_entity_idx"])
        key = f"{tid}|L{lidx}"
        if e["norm_poly_type"] == "proteinChain":
            puid = prot_idx["target_local_entity_to_puid"][key]
            prot_paths[lidx] = (by_role[f"blind_prot_msa_{puid}_pairing.a3m"], by_role[f"blind_prot_msa_{puid}_non_pairing.a3m"])
        else:
            ruid = s2b_aud["target_local_entity_to_ruid"][key]
            rna_paths[lidx] = by_role[f"blind_rna_a3m_{ruid}"]

    f0_all, aa0, tok_is_rna, _ = s2b_mod.build_multi_entity_protenix_features_blind(
        tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=False, base_feat_m0=None,
    )
    f1_all, _, tok_is_rna1, _ = s2b_mod.build_multi_entity_protenix_features_blind(
        tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=True, base_feat_m0=f0_all,
    )
    if sha256_tensor(tok_is_rna) != sha256_tensor(tok_is_rna1):
        raise IntegrityHardAbortError(f"ERR_RNA_MASK_DRIFT_{tid}")
    n_tokens = int(len(tok_is_rna))
    if n_tokens != int(mtgt["total_ba1_len"]) or n_tokens > LOCKED_MAX_TOKENS:
        raise IntegrityHardAbortError(f"ERR_TOKEN_HARD_CAP_{tid}_{n_tokens}")

    per_key_s2b = s2b_rec["per_key_raw_byte_audit"]
    me0: Dict[str, torch.Tensor] = {}
    me1: Dict[str, torch.Tensor] = {}
    passed_summary: Dict[str, Any] = {}
    for k in MODEL_ENTRY_ALL_KEYS:
        v0, v1 = f0_all[k], f1_all[k]
        if (not torch.is_tensor(v0)) or (not torch.is_tensor(v1)):
            raise IntegrityHardAbortError(f"ERR_NOT_TENSOR_{tid}_{k}")
        s0, s1 = sha256_tensor(v0), sha256_tensor(v1)
        if s0 != per_key_s2b[k]["m0"]["raw_bytes_sha256"] or s1 != per_key_s2b[k]["m1"]["raw_bytes_sha256"]:
            raise IntegrityHardAbortError(f"ERR_33KEY_SHA_DRIFT_{tid}_{k}")
        if list(v0.shape) != per_key_s2b[k]["m0"]["shape"] or str(v0.dtype) != per_key_s2b[k]["m0"]["dtype"]:
            raise IntegrityHardAbortError(f"ERR_33KEY_SHAPE_M0_{tid}_{k}")
        if list(v1.shape) != per_key_s2b[k]["m1"]["shape"] or str(v1.dtype) != per_key_s2b[k]["m1"]["dtype"]:
            raise IntegrityHardAbortError(f"ERR_33KEY_SHAPE_M1_{tid}_{k}")
        me0[k] = v0; me1[k] = v1
        passed_summary[k] = {"shape": list(v0.shape), "dtype": str(v0.dtype), "m0_sha": s0, "m1_sha": s1}
    if "constraint_feature" in me0 or "constraint_feature" in me1 or len(me0) != 33 or len(me1) != 33:
        raise IntegrityHardAbortError(f"ERR_33KEY_SET_{tid}")
    for nk in MODEL_ENTRY_NON_MSA_KEYS:
        if sha256_tensor(me0[nk]) != sha256_tensor(me1[nk]):
            raise IntegrityHardAbortError(f"ERR_NON_MSA_DRIFT_{tid}_{nk}")
    pm = ~tok_is_rna
    prot_5slice_shas: Dict[str, str] = {}
    for sk in MODEL_ENTRY_MSA_KEYS:
        sl0 = me0[sk][:, pm] if (me0[sk].ndim == 2 and me0[sk].shape[1] == n_tokens) else me0[sk][pm]
        sl1 = me1[sk][:, pm] if (me1[sk].ndim == 2 and me1[sk].shape[1] == n_tokens) else me1[sk][pm]
        s0, s1 = sha256_tensor(sl0), sha256_tensor(sl1)
        if s0 != s1:
            raise IntegrityHardAbortError(f"ERR_PROT_SLICE_DRIFT_{tid}_{sk}")
        prot_5slice_shas[sk] = s0

    a2t_np = f0_all["atom_to_token_idx"].cpu().numpy()
    tok_asym_np = f0_all["asym_id"].cpu().numpy()
    atom_asym_np = tok_asym_np[a2t_np]
    asym_to_cid: Dict[int, str] = {}
    for ai_i in range(len(aa0)):
        ay = int(atom_asym_np[ai_i]); cs = str(aa0.chain_id[ai_i]).strip()
        if ay in asym_to_cid:
            assert asym_to_cid[ay] == cs
        else:
            asym_to_cid[ay] = cs
    exp_specs: Dict[str, Tuple[str, int]] = {}
    exp_seqs: Dict[str, Tuple[str, List[str]]] = {}
    ay_cur = 0
    for e in sorted(mtgt["entities"], key=lambda x: int(x["local_entity_idx"])):
        ctype = "PROT" if e["norm_poly_type"] == "proteinChain" else "RNA"
        rlist = [_AA1_TO_AA3[ch] for ch in e["canonical_seq"]] if ctype == "PROT" else list(e["canonical_seq"])
        for _ in range(int(e["ba1_copies"])):
            cs = asym_to_cid[ay_cur]
            exp_specs[cs] = (ctype, int(e["seq_len"]))
            exp_seqs[cs] = (ctype, rlist)
            ay_cur += 1
    assert ay_cur == len(asym_to_cid)

    topo = lr_mod.build_canonical_topology_v3(
        chain_ids=[str(c).strip() for c in aa0.chain_id],
        res_ids=[int(r) for r in aa0.res_id],
        res_names=[str(r).strip().upper() for r in aa0.res_name],
        atom_names=[str(a).strip() for a in aa0.atom_name],
        is_prot_atom=[bool(x) for x in f0_all["is_protein"].cpu().numpy().tolist()],
        is_rna_atom=[bool(x) for x in f0_all["is_rna"].cpu().numpy().tolist()],
        ccd_bonds_array=aa0.bonds.as_array().tolist(),
        require_terminal_caps=True,
        expected_chain_specs=exp_specs,
        expected_chain_sequences=exp_seqs,
    )
    if topo["topology_sha256"] != s2b_rec["localrel_v3_topology_verified"]["topology_sha256"]:
        raise IntegrityHardAbortError(f"ERR_TOPO_SHA_DRIFT_{tid}")

    return {
        "tid": tid, "n_tokens": n_tokens, "n_atoms": int(topo["n_atoms"]),
        "tok_is_rna": tok_is_rna, "tok_is_prot": ~tok_is_rna,
        "me0": me0, "me1": me1, "topo": topo, "atom_array": aa0,
        "target_m1_ge25_active_status": s2b_rec["target_m1_ge25_active_status"],
        "prot_msa_5slice_raw_shas": prot_5slice_shas,
        "model_entry_33key_summary_sha256": sha256_bytes(json.dumps(passed_summary, sort_keys=True, separators=(",", ":")).encode("utf-8")),
    }


# =============================================================================
# 3. UNMODIFIED PROTENIX-V2 HOST, MSA TAPE & COMPLETE 200-STEP RNG+AUG OBSERVER
# =============================================================================
def build_raw_protenix_v2_host(device: torch.device) -> Tuple[Any, Any]:
    from configs.configs_base import configs as base_cfg
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs
    from protenix.model.protenix import Protenix

    if sha256_file(PINNED_BASE_CKPT) != PINNED_BASE_CKPT_SHA:
        raise IntegrityHardAbortError("ERR_BASE_CKPT_SHA_MISMATCH")
    cfg_dict = deep_update(
        copy.deepcopy({**base_cfg, "data": data_configs, **inference_configs}),
        model_configs["protenix-v2"],
    )
    cfg = parse_configs(configs=cfg_dict, arg_str="", fill_required_with_null=True)
    cfg.model.N_cycle = 10
    cfg.sample_diffusion.N_sample = 5
    cfg.use_template = False
    cfg.use_rna_msa = False
    cfg.use_msa = True
    cfg.msa_pair_as_unpair = True
    cfg.dtype = "fp32"

    def _blank(w: torch.Tensor, *a: Any, **kw: Any) -> None:
        with torch.no_grad():
            w.fill_(float("nan"))

    with patch("protenix.model.triangular.layers.trunc_normal_init_", _blank), patch(
        "protenix.model.modules.primitives.trunc_normal_init_", _blank
    ):
        v2 = Protenix(cfg)

    lock_fp32_deterministic_gpu()
    sd = {
        k.removeprefix("module."): x
        for k, x in torch.load(PINNED_BASE_CKPT, weights_only=True, map_location="cpu", mmap=True)["model"].items()
    }
    v2.load_state_dict(sd, strict=True)
    v2.float().to(device).eval().requires_grad_(False)
    del sd
    return v2, cfg


class ControlledFullRowMSATape:
    def __init__(self, n_msa_rows: int, tok_is_prot: torch.Tensor, seed: int = LOCKED_TRUNK_SEED) -> None:
        self.n_msa_rows = int(n_msa_rows)
        self.tok_is_prot = tok_is_prot.clone()
        self.seed = int(seed)
        self.recorded_indices: List[List[int]] = []
        self.observed_cutoffs: List[int] = []
        self.post_subsample_prot_msa_shas: List[str] = []
        self.post_subsample_prot_del_val_shas: List[str] = []
        self.post_subsample_prot_has_del_shas: List[str] = []

    @contextlib.contextmanager
    def intercept(self, cyc: int, *, replay_from: Optional["ControlledFullRowMSATape"] = None):
        from protenix.model.modules import pairformer as ptx_pairformer
        orig_fn = ptx_pairformer.sample_msa_feature_dict_random_without_replacement

        def _wrapped(
            feat_dict: Dict[str, torch.Tensor], dim_dict: Dict[str, int],
            cutoff: int = LOCKED_EXPECTED_MSA_CUTOFF, lower_bound: int = 1, strategy: str = "random",
        ) -> Dict[str, torch.Tensor]:
            msa_len = int(feat_dict["msa"].size(dim_dict["msa"]))
            self.observed_cutoffs.append(int(cutoff))
            if int(cutoff) != LOCKED_EXPECTED_MSA_CUTOFF:
                raise IntegrityHardAbortError(f"ERR_MSA_CUTOFF_{cutoff}")
            if msa_len <= cutoff:
                idx = torch.arange(msa_len, device=feat_dict["msa"].device, dtype=torch.long)
            elif replay_from is not None:
                idx = torch.tensor(replay_from.recorded_indices[cyc], device=feat_dict["msa"].device, dtype=torch.long)
            else:
                g = torch.Generator(device="cpu").manual_seed(self.seed + cyc * 1009)
                perm = torch.randperm(msa_len - lower_bound, generator=g)[: cutoff - lower_bound] + lower_bound
                idx = torch.cat([torch.arange(lower_bound, dtype=torch.long), perm], dim=0).to(feat_dict["msa"].device)
            self.recorded_indices.append(idx.detach().cpu().tolist())
            out = {k: (torch.index_select(v, dim=dim_dict[k], index=idx) if k in dim_dict else v) for k, v in feat_dict.items()}
            pm = self.tok_is_prot.to(out["msa"].device)
            self.post_subsample_prot_msa_shas.append(sha256_tensor(out["msa"][:, pm]))
            self.post_subsample_prot_del_val_shas.append(sha256_tensor(out["deletion_value"][:, pm]))
            self.post_subsample_prot_has_del_shas.append(sha256_tensor(out["has_deletion"][:, pm]))
            return out

        ptx_pairformer.sample_msa_feature_dict_random_without_replacement = _wrapped
        try:
            yield
        finally:
            ptx_pairformer.sample_msa_feature_dict_random_without_replacement = orig_fn

    def tape_sha256(self) -> str:
        return sha256_bytes(json.dumps(self.recorded_indices, separators=(",", ":")).encode("utf-8"))


class ReadOnlyAugmentationAndDiffusionObserver:
    def __init__(self, inner_net: Callable[..., torch.Tensor], device: torch.device) -> None:
        self._inner = inner_net
        self._device = device
        self.aug_records: List[Dict[str, Any]] = []
        self.step_records: List[Dict[str, Any]] = []

    def _cuda_rng(self) -> str:
        return sha256_tensor(torch.cuda.get_rng_state(self._device)) if self._device.type == "cuda" else ""

    @contextlib.contextmanager
    def intercept_uniform_random_rotation(self):
        from protenix.model import utils as ptx_utils
        orig_rot_fn = ptx_utils.uniform_random_rotation

        def _wrapped_rot(N_sample: int = 1) -> torch.Tensor:
            pre_np = sha256_np_rng_state()
            pre_cpu = sha256_tensor(torch.get_rng_state())
            pre_cuda = self._cuda_rng()
            rot = orig_rot_fn(N_sample=N_sample)
            self.aug_records.append({
                "call_idx": len(self.aug_records), "n_sample": int(N_sample),
                "rot_shape": list(rot.shape), "rot_dtype": str(rot.dtype),
                "rot_matrix_raw_sha256": sha256_tensor(rot),
                "pre_np_rng_sha256": pre_np, "post_np_rng_sha256": sha256_np_rng_state(),
                "pre_cpu_rng_sha256": pre_cpu, "post_cpu_rng_sha256": sha256_tensor(torch.get_rng_state()),
                "pre_cuda_rng_sha256": pre_cuda, "post_cuda_rng_sha256": self._cuda_rng(),
            })
            return rot

        ptx_utils.uniform_random_rotation = _wrapped_rot
        try:
            yield
        finally:
            ptx_utils.uniform_random_rotation = orig_rot_fn

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        step = len(self.step_records)
        if len(self.aug_records) != step + 1:
            raise IntegrityHardAbortError(f"ERR_AUG_STEP_DESYNC_STEP_{step}_AUGS_{len(self.aug_records)}")
        pre_cpu = sha256_tensor(torch.get_rng_state())
        pre_cuda = self._cuda_rng()
        pre_np = sha256_np_rng_state()
        xn_sha = sha256_tensor(kwargs["x_noisy"])
        th_sha = sha256_tensor(kwargs["t_hat_noise_level"])
        x0_out = self._inner(**kwargs)
        self.step_records.append({
            "step": step, "x_noisy_sha256": xn_sha, "t_hat_sha256": th_sha,
            "x0_out_sha256": sha256_tensor(x0_out),
            "pre_cpu_rng_sha256": pre_cpu, "post_cpu_rng_sha256": sha256_tensor(torch.get_rng_state()),
            "pre_cuda_rng_sha256": pre_cuda, "post_cuda_rng_sha256": self._cuda_rng(),
            "pre_np_rng_sha256": pre_np, "post_np_rng_sha256": sha256_np_rng_state(),
        })
        return x0_out

    def step_trace_sha256(self) -> str:
        return sha256_bytes(json.dumps({"steps": self.step_records, "augs": self.aug_records}, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def full_rng_and_aug_trace_sha256(self) -> str:
        proj = {
            "aug_call_count": len(self.aug_records),
            "augs": self.aug_records,
            "step_rngs": [
                {
                    "step": s["step"],
                    "pre_cpu_rng_sha256": s["pre_cpu_rng_sha256"], "post_cpu_rng_sha256": s["post_cpu_rng_sha256"],
                    "pre_cuda_rng_sha256": s["pre_cuda_rng_sha256"], "post_cuda_rng_sha256": s["post_cuda_rng_sha256"],
                    "pre_np_rng_sha256": s["pre_np_rng_sha256"], "post_np_rng_sha256": s["post_np_rng_sha256"],
                }
                for s in self.step_records
            ],
        }
        return sha256_bytes(json.dumps(proj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


@contextlib.contextmanager
def _chunked_fp32_transition_ctx():
    """Bit-exact FP32 inference chunking for Protenix `Transition.forward` (zero edits to /Protenix/)."""
    import torch.nn.functional as F
    from protenix.model.modules.primitives import Transition

    orig_fwd = Transition.forward

    def _chunked_fwd(self: Any, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return orig_fwd(self, x)
        other_dims = x.shape[:-1]
        dim_size = x.shape[-1]
        size = x.shape[-2]
        x_flat = x.reshape(-1, dim_size)
        n_rows = int(x_flat.shape[0])
        chunk_num = 16 if n_rows > 2_000_000 else (8 if (size >= 3200 or n_rows > 1_000_000) else 1)
        if chunk_num == 1:
            return orig_fwd(self, x)
        chunks = torch.chunk(x_flat, chunk_num, dim=-2)
        outputs = torch.empty((n_rows, self.c_in), dtype=x_flat.dtype, device=x_flat.device)
        start = 0
        for chunk in chunks:
            y = self.layernorm1(chunk)
            a = self.linear_no_bias_a(y)
            a = F.silu(a, True)
            b = self.linear_no_bias_b(y)
            del y
            b *= a
            del a
            b = self.linear_no_bias(b)
            outputs[start : start + b.shape[0]] = b
            start += b.shape[0]
            del b
        return outputs.reshape(*other_dims, self.c_in)

    Transition.forward = _chunked_fwd  # type: ignore[assignment]
    try:
        yield
    finally:
        Transition.forward = orig_fwd  # type: ignore[assignment]


@torch.no_grad()
def run_trunk_and_two_sets_raw(
    v2: Any, cfg: Any, model_entry_cpu: Dict[str, torch.Tensor], tok_is_prot: torch.Tensor, device: torch.device,
    *, replay_tape: Optional[ControlledFullRowMSATape] = None,
) -> Dict[str, Any]:
    from protenix.model import generator as ptx_gen
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    lock_fp32_deterministic_gpu()
    assert not v2.training
    seed_everything(LOCKED_TRUNK_SEED, deterministic=True)
    torch.cuda.manual_seed_all(LOCKED_TRUNK_SEED)

    keys_before = frozenset(model_entry_cpu.keys())
    work_copy = {k: v for k, v in model_entry_cpu.items()}
    f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(work_copy, device)))
    assert "constraint_feature" not in f
    assert not bool(f["template_all_atom_mask"].any().item())
    derived_keys = sorted(set(f.keys()) - keys_before)
    assert {"relp", "d_lm", "v_lm", "pad_info"}.issubset(set(derived_keys))

    n_tok = int(len(f["token_index"]))
    chunk_size = 32 if n_tok > 1500 else (128 if n_tok > 700 else None)
    tape = ControlledFullRowMSATape(int(f["msa"].shape[0]), tok_is_prot=tok_is_prot, seed=LOCKED_TRUNK_SEED)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with _chunked_fp32_transition_ctx():
        s_inputs = v2.input_embedder(f, inplace_safe=False, chunk_size=chunk_size)
        s_init = v2.linear_no_bias_sinit(s_inputs)
        z_init = v2.linear_no_bias_zinit1(s_init)[..., None, :] + v2.linear_no_bias_zinit2(s_init)[..., None, :, :]
        z_init = z_init + v2.relative_position_encoding(f["relp"])
        z_init = z_init + v2.linear_no_bias_token_bond(f["token_bonds"].unsqueeze(dim=-1))

        ss = torch.zeros_like(s_init)
        zz = torch.zeros_like(z_init)
        for cyc in range(10):
            z_pre = z_init + v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(zz))
            if v2.template_embedder.n_blocks > 0:
                z_pre = z_pre + v2.template_embedder(
                    f, z_pre, triangle_multiplicative="torch", triangle_attention="torch",
                    inplace_safe=False, chunk_size=chunk_size,
                )
            with tape.intercept(cyc, replay_from=replay_tape):
                z_post = v2.msa_module(
                    f, z_pre, s_inputs, pair_mask=None,
                    triangle_multiplicative="torch", triangle_attention="torch",
                    inplace_safe=False, chunk_size=chunk_size,
                )
            del z_pre
            s_cur = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss))
            z_cur = z_post
            del z_post
            for blk in v2.pairformer_stack.blocks:
                s_cur, z_cur = blk(
                    s_cur, z_cur, pair_mask=None,
                    triangle_multiplicative="torch", triangle_attention="torch",
                    inplace_safe=False, chunk_size=chunk_size,
                )
            ss, zz = s_cur, z_cur
            del s_cur, z_cur
        del z_init, s_init

    torch.cuda.synchronize()
    trunk_s = round(time.perf_counter() - t0, 3)
    vram_trunk = check_vram()
    assert torch.isfinite(s_inputs).all() and torch.isfinite(ss).all() and torch.isfinite(zz).all()
    if len(tape.recorded_indices) != 10 or tape.observed_cutoffs != [LOCKED_EXPECTED_MSA_CUTOFF] * 10:
        raise IntegrityHardAbortError("ERR_TAPE_LEN_OR_CUTOFF")
    if replay_tape is not None:
        if (
            tape.recorded_indices != replay_tape.recorded_indices
            or tape.post_subsample_prot_msa_shas != replay_tape.post_subsample_prot_msa_shas
            or tape.post_subsample_prot_del_val_shas != replay_tape.post_subsample_prot_del_val_shas
            or tape.post_subsample_prot_has_del_shas != replay_tape.post_subsample_prot_has_del_shas
        ):
            raise IntegrityHardAbortError("ERR_MSA_TAPE_OR_PROT_SLICE_REPLAY_MISMATCH")

    logits = v2.distogram_head(zz)
    diff = v2.diffusion_module
    pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)
    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    p_lm, c_l = diff.atom_attention_encoder.prepare_cache(**{a: f[a] for a in req}, r_l=True, z=pc, inplace_safe=False)
    noise_sched = v2.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)
    contact_probs = sample_confidence.compute_contact_prob(
        distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
    )

    sets_out: Dict[str, Any] = {}
    for set_name in LOCKED_SETS_2:
        seed = LOCKED_SET_SEEDS[set_name]
        lock_fp32_deterministic_gpu()
        seed_everything(seed, deterministic=True)
        torch.cuda.manual_seed_all(seed)
        pre_cpu_rng = sha256_tensor(torch.get_rng_state())
        pre_cuda_rng = sha256_tensor(torch.cuda.get_rng_state(device))
        pre_np_rng = sha256_np_rng_state()
        obs = ReadOnlyAugmentationAndDiffusionObserver(diff, device=device)

        torch.cuda.reset_peak_memory_stats(device)
        td0 = time.perf_counter()
        with obs.intercept_uniform_random_rotation():
            x_pred = ptx_gen.sample_diffusion(
                denoise_net=obs, input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=None,
                pair_z=pc, p_lm=p_lm, c_l=c_l, noise_schedule=noise_sched, N_sample=5,
                gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5,
                diffusion_chunk_size=None, inplace_safe=False, attn_chunk_size=None,
                enable_efficient_fusion=False, guidance_configs=None,
            )
        torch.cuda.synchronize()
        diff_s = round(time.perf_counter() - td0, 3)
        vram_diff = check_vram()
        post_cpu_rng = sha256_tensor(torch.get_rng_state())
        post_cuda_rng = sha256_tensor(torch.cuda.get_rng_state(device))
        post_np_rng = sha256_np_rng_state()
        if len(obs.step_records) != 200 or len(obs.aug_records) != 200:
            raise IntegrityHardAbortError("ERR_200STEP_COUNT")
        x_cpu = x_pred.detach().cpu().contiguous()

        with _chunked_fp32_transition_ctx():
            plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
                input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=zz, pair_mask=None,
                x_pred_coords=x_pred, triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        conf_shas = {
            "plddt_logits_sha256": sha256_tensor(plddt_l),
            "pae_logits_sha256": sha256_tensor(pae_l),
            "pde_logits_sha256": sha256_tensor(pde_l),
        }
        sc_list, _ = sample_confidence.compute_full_data_and_summary(
            configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
            contact_probs=contact_probs, token_asym_id=f["asym_id"], token_has_frame=f["has_frame"],
            atom_coordinate=x_pred, atom_to_token_idx=f["atom_to_token_idx"],
            atom_is_polymer=1 - f["is_ligand"], N_recycle=10, interested_atom_mask=None,
            return_full_data=False, mol_id=None, elements_one_hot=None,
        )
        conf_list = [
            {k: safe_finite_float_or_none(sc[k]) for k in ("ranking_score", "has_clash", "ptm", "plddt", "iptm") if k in sc}
            for sc in sc_list
        ]
        vram_conf = check_vram()
        sets_out[set_name] = {
            "seed": seed, "x_raw_f32": x_cpu,
            "coords_sha256": sha256_tensor(x_cpu),
            "diff_s": diff_s, "vram_diff": vram_diff, "vram_after_conf": vram_conf,
            "pre_cpu_rng_sha256": pre_cpu_rng, "pre_cuda_rng_sha256": pre_cuda_rng, "pre_np_rng_sha256": pre_np_rng,
            "post_cpu_rng_sha256": post_cpu_rng, "post_cuda_rng_sha256": post_cuda_rng, "post_np_rng_sha256": post_np_rng,
            "aug_call_count": len(obs.aug_records),
            "step_trace_sha256": obs.step_trace_sha256(),
            "full_rng_and_aug_trace_sha256": obs.full_rng_and_aug_trace_sha256(),
            "confidence": conf_list,
            "confidence_tensor_shas": conf_shas,
        }
        del x_pred, plddt_l, pae_l, pde_l
        torch.cuda.empty_cache()

    out = {
        "trunk_s": trunk_s, "vram_trunk": vram_trunk, "derived_feature_keys": derived_keys,
        "msa_tape": tape, "msa_tape_sha256": tape.tape_sha256(),
        "msa_observed_cutoffs": list(tape.observed_cutoffs),
        "msa_rows_per_cycle": [len(ix) for ix in tape.recorded_indices],
        "post_subsample_prot_msa_shas": list(tape.post_subsample_prot_msa_shas),
        "post_subsample_prot_del_val_shas": list(tape.post_subsample_prot_del_val_shas),
        "post_subsample_prot_has_del_shas": list(tape.post_subsample_prot_has_del_shas),
        "ss_sha256": sha256_tensor(ss), "zz_sha256": sha256_tensor(zz),
        "sets": sets_out,
    }
    del f, s_inputs, ss, zz, logits, pc, p_lm, c_l, noise_sched, contact_probs
    gc.collect()
    torch.cuda.empty_cache()
    return out


# =============================================================================
# 4. BLIND SINGLE-SLOT LOCALREL V3 V3 (E6 SAFE ROUTING + POOL-CRASH GUARD)
# =============================================================================
_WORKER_LR_MOD: Any = None


def _init_lrel_worker() -> None:
    global _WORKER_LR_MOD
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    assert os.environ.get("OMP_NUM_THREADS") == "1"
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.cuda.is_initialized(), "ERR_LREL_WORKER_CUDA_MUST_NOT_BE_INIT"
    _WORKER_LR_MOD = load_verified_mod(PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA, "lr_v3_worker_v3")


def _run_single_slot_raw_and_lrel_worker(args_tuple: Tuple[int, Optional[np.ndarray], Dict[str, Any], bool]) -> Dict[str, Any]:
    slot_idx, x_raw_f32, topo, test_raise = args_tuple
    lr = _WORKER_LR_MOD
    n_atoms = int(topo["n_atoms"])
    nan_f64 = np.full((n_atoms, 3), np.nan, dtype=np.float64)

    if x_raw_f32 is None or x_raw_f32.shape != (n_atoms, 3) or (not np.isfinite(x_raw_f32).all()):
        return {
            "slot_idx": int(slot_idx), "raw_exec_ok": False, "geom_raw": None,
            "x_lrel_f64": nan_f64, "lrel_exec_ok": False,
            "lrel_meta": {"ok": False, "reason": "RAW_SLOT_MISSING_OR_NONFINITE"}, "geom_lrel": None,
        }

    x_raw_f64 = np.asarray(x_raw_f32, dtype=np.float64)
    # Wrap RAW geometry verifier in try/except as well (§284.2 #1)!
    try:
        geom_raw = lr.verify_full_complex_geometry_v3_fp64(x_raw_f64, topo)
    except Exception as exc:
        return {
            "slot_idx": int(slot_idx), "raw_exec_ok": False, "geom_raw": None,
            "x_lrel_f64": nan_f64, "lrel_exec_ok": False,
            "lrel_meta": {"ok": False, "reason": f"RAW_GEOM_EXCEPTION_{type(exc).__name__}"}, "geom_lrel": None,
        }

    try:
        if test_raise:
            raise RuntimeError("SYNTHETIC_INJECTED_LREL_WORKER_CRASH")
        x_lrel_f64, lr_meta = lr.run_blind_localrel_v3_v3_single_slot(x_raw_f64, topo, step_observer=None)
        lrel_ok = bool(lr_meta.get("ok") is True)
        if lrel_ok:
            x_lrel_arr = np.asarray(x_lrel_f64, dtype=np.float64)
            if x_lrel_arr.shape != (n_atoms, 3) or (not np.isfinite(x_lrel_arr).all()):
                raise RuntimeError("ERR_LREL_RETURNED_NONFINITE_WHILE_OK_TRUE")
            geom_lrel = lr.verify_full_complex_geometry_v3_fp64(x_lrel_arr, topo)
            assert geom_lrel == lr_meta["geom_after"], f"Slot {slot_idx} LREL geom_after mismatch!"
        else:
            x_lrel_arr = nan_f64
            geom_lrel = None
        return {
            "slot_idx": int(slot_idx), "raw_exec_ok": True, "geom_raw": geom_raw,
            "x_lrel_f64": x_lrel_arr, "lrel_exec_ok": lrel_ok,
            "lrel_meta": {k: v for k, v in lr_meta.items() if k not in ("geom_before", "geom_after")},
            "geom_lrel": geom_lrel,
        }
    except Exception as exc:
        return {
            "slot_idx": int(slot_idx), "raw_exec_ok": True, "geom_raw": geom_raw,
            "x_lrel_f64": nan_f64, "lrel_exec_ok": False,
            "lrel_meta": {"ok": False, "reason": f"WORKER_EXCEPTION_{type(exc).__name__}"}, "geom_lrel": None,
        }


def run_blind_localrel_and_select_for_set(
    *,
    raw_slots_present: Dict[int, Optional[np.ndarray]],
    raw_confidence_by_slot: Dict[int, Dict[str, Optional[float]]],
    topo: Dict[str, Any],
    g0v3_mod: Any,
    sel_v4_mod: Any,
    lr_mod: Any,
    n_workers: int = 5,
    _test_inject_crash_slot: Optional[int] = None,
    _test_inject_pool_crash: bool = False,
) -> Dict[str, Any]:
    n_atoms = int(topo["n_atoms"])
    x_raw_stack = np.full((5, n_atoms, 3), np.nan, dtype=np.float32)
    tasks: List[Tuple[int, Optional[np.ndarray], Dict[str, Any], bool]] = []
    for s in range(5):
        arr = raw_slots_present.get(s)
        if arr is not None:
            a32 = np.asarray(arr, dtype=np.float32)
            if a32.shape == (n_atoms, 3):
                x_raw_stack[s] = a32
        tasks.append((s, (x_raw_stack[s].copy() if arr is not None else None), topo, (_test_inject_crash_slot == s)))

    x_raw_f32_5 = torch.from_numpy(x_raw_stack).contiguous()
    t0 = time.perf_counter()
    if _test_inject_pool_crash:
        raise TargetStageFailure(stage="LREL_POOL_CRASH", reason="SYNTHETIC_BROKEN_PROCESS_POOL", completed_groups=[], completed_slots_by_group={})
    if n_workers <= 1:
        global _WORKER_LR_MOD
        _WORKER_LR_MOD = lr_mod
        slot_outs = [_run_single_slot_raw_and_lrel_worker(t) for t in tasks]
    else:
        try:
            with ProcessPoolExecutor(
                max_workers=min(5, n_workers),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_lrel_worker,
            ) as ex:
                slot_outs = list(ex.map(_run_single_slot_raw_and_lrel_worker, tasks))
        except Exception as exc:
            raise TargetStageFailure(stage="LREL_POOL_CRASH", reason=f"{type(exc).__name__}", completed_groups=[], completed_slots_by_group={}) from exc
    slot_outs.sort(key=lambda r: r["slot_idx"])
    lrel_wall_s = round(time.perf_counter() - t0, 3)

    x_lrel_f64_5 = torch.from_numpy(np.stack([r["x_lrel_f64"] for r in slot_outs], axis=0)).contiguous()
    assert x_lrel_f64_5.dtype == torch.float64 and x_lrel_f64_5.shape == (5, n_atoms, 3)

    raw_slots_v4: Dict[int, Dict[str, Any]] = {}
    lrel_slots_v4: Dict[int, Dict[str, Any]] = {}
    per_slot_audit: List[Dict[str, Any]] = []
    for s in range(5):
        r = slot_outs[s]
        raw_ok = bool(r["raw_exec_ok"])
        lrel_ok = bool(r["lrel_exec_ok"])
        conf_s = dict(raw_confidence_by_slot.get(s, {})) if raw_ok else {}
        raw_rs = safe_finite_float_or_none(conf_s.get("ranking_score")) if raw_ok else None
        if raw_ok:
            conf_s["ranking_score"] = raw_rs
        raw_slots_v4[s] = {
            "exec_ok": raw_ok, "geom_feasible": (bool(r["geom_raw"]["feasible"]) if raw_ok else None),
            "raw_rank_score": raw_rs, "complete_pr_dockq": None,
        }
        lrel_slots_v4[s] = {
            "exec_ok": lrel_ok, "geom_feasible": (bool(r["geom_lrel"]["feasible"]) if lrel_ok else None),
            "raw_rank_score": raw_rs, "complete_pr_dockq": None,
        }
        per_slot_audit.append({
            "slot_idx": s, "raw_exec_ok": raw_ok, "raw_rank_score": raw_rs, "raw_confidence": conf_s,
            "raw_coords_sha256": sha256_tensor(x_raw_f32_5[s]), "raw_geom": r["geom_raw"],
            "lrel_exec_ok": lrel_ok, "lrel_coords_f64_sha256": sha256_tensor(x_lrel_f64_5[s]),
            "lrel_meta": r["lrel_meta"], "lrel_geom": r["geom_lrel"],
        })

    sel_raw = sel_v4_mod.select_top1_and_classify_arm_set_v4(raw_slots_v4, raw_slot_records_by_idx=raw_slots_v4, g0v3_mod=g0v3_mod)
    sel_lrel = sel_v4_mod.select_top1_and_classify_arm_set_v4(lrel_slots_v4, raw_slot_records_by_idx=raw_slots_v4, g0v3_mod=g0v3_mod)
    return {
        "x_raw_f32_5": x_raw_f32_5, "x_lrel_f64_5": x_lrel_f64_5,
        "raw_coords_f32_sha256": sha256_tensor(x_raw_f32_5),
        "lrel_coords_f64_sha256": sha256_tensor(x_lrel_f64_5),
        "lrel_wall_s": lrel_wall_s, "per_slot_audit": per_slot_audit,
        "selection_raw": sel_raw, "selection_lrel": sel_lrel,
    }


def _extract_proven_5slot_raw_and_conf(
    raw_obj: Any, conf_obj: Any, n_atoms: int, group_tag: str, completed_groups: List[str], completed_slots: Dict[str, List[int]],
) -> Tuple[Dict[int, Optional[np.ndarray]], Dict[int, Dict[str, Optional[float]]], torch.Tensor]:
    """Strict §284.2 #1 slot-container validator:
    - If `raw_obj` is a dict keyed by proven strict ints `0..4`, preserves exact slot indices without re-indexing;
    - If `raw_obj` is a tensor/ndarray, REQUIRES `shape == (5, n_atoms, 3)` — NEVER guesses slot indices on `(4, ...)` or `(0, ...)`!;
    - If `conf_obj` has fewer than 5 entries (e.g. `(5, 4)`), preserves all 5 valid RAW coords/geom and leaves missing slot confidence empty (`raw_rank_score=None`) -> E6 `FEASIBLE_RANK_SCORE_NONFINITE`!"""
    raw_slots: Dict[int, Optional[np.ndarray]] = {s: None for s in range(5)}
    if isinstance(raw_obj, dict):
        for k, v in raw_obj.items():
            if type(k) is not int or k < 0 or k > 4:
                raise TargetStageFailure(stage="RAW_SHAPE_CONTRACT", reason=f"INVALID_SLOT_KEY_{group_tag}_{k!r}", completed_groups=completed_groups, completed_slots_by_group=completed_slots)
            if v is not None:
                arr = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
                if arr.shape != (n_atoms, 3):
                    raise TargetStageFailure(stage="RAW_SHAPE_CONTRACT", reason=f"BAD_SLOT_SHAPE_{group_tag}_s{k}_{list(arr.shape)}", completed_groups=completed_groups, completed_slots_by_group=completed_slots)
                raw_slots[k] = np.asarray(arr, dtype=np.float32)
    else:
        arr_all = raw_obj.detach().cpu().numpy() if torch.is_tensor(raw_obj) else np.asarray(raw_obj)
        if arr_all.ndim != 3 or arr_all.shape[0] != 5 or arr_all.shape[1] != n_atoms or arr_all.shape[2] != 3:
            raise TargetStageFailure(
                stage="RAW_SHAPE_CONTRACT",
                reason=f"UNPROVEN_SLOT_INDICES_SHAPE_{group_tag}_{list(arr_all.shape)}_EXP_5x{n_atoms}x3",
                completed_groups=completed_groups, completed_slots_by_group=completed_slots,
            )
        for s in range(5):
            raw_slots[s] = np.asarray(arr_all[s], dtype=np.float32)

    conf_by_slot: Dict[int, Dict[str, Optional[float]]] = {s: {} for s in range(5)}
    if isinstance(conf_obj, dict):
        for k, v in conf_obj.items():
            if type(k) is int and 0 <= k <= 4 and isinstance(v, dict):
                conf_by_slot[k] = {ck: safe_finite_float_or_none(cv) for ck, cv in v.items()}
    elif isinstance(conf_obj, (list, tuple)):
        if len(conf_obj) > 5:
            raise TargetStageFailure(stage="RAW_CONF_CONTRACT", reason=f"TOO_MANY_CONF_ENTRIES_{group_tag}_{len(conf_obj)}", completed_groups=completed_groups, completed_slots_by_group=completed_slots)
        for s in range(len(conf_obj)):
            if isinstance(conf_obj[s], dict):
                conf_by_slot[s] = {ck: safe_finite_float_or_none(cv) for ck, cv in conf_obj[s].items()}
    else:
        raise TargetStageFailure(stage="RAW_CONF_CONTRACT", reason=f"INVALID_CONF_CONTAINER_{group_tag}", completed_groups=completed_groups, completed_slots_by_group=completed_slots)

    x_stack = np.full((5, n_atoms, 3), np.nan, dtype=np.float32)
    for s in range(5):
        if raw_slots[s] is not None:
            x_stack[s] = raw_slots[s]
    return raw_slots, conf_by_slot, torch.from_numpy(x_stack).contiguous()


# =============================================================================
# 5. AIRTIGHT PAIRED RELOAD VERIFIER, COMPLETE PILOT ANCHOR & 3-FILE COMMIT
# =============================================================================
def _extract_pilot_anchor_v3(rec_obj: Dict[str, Any], engine_script_sha: str) -> Dict[str, Any]:
    """Complete deterministic projection closing §284.2 #2 (includes ALL per-slot confidences,
    raw_rank_score, exec_ok, geom, set seeds, pre/post RNG states, and version/manifest anchors!)."""
    return {
        "opaque_target_id": rec_obj["opaque_target_id"],
        "n_tokens": rec_obj["n_tokens"],
        "n_atoms": rec_obj["n_atoms"],
        "target_m1_ge25_active_status": rec_obj["target_m1_ge25_active_status"],
        "topology_sha256": rec_obj["topology_sha256"],
        "model_entry_33key_summary_sha256": rec_obj["model_entry_33key_summary_sha256"],
        "prot_msa_5slice_raw_shas": rec_obj["prot_msa_5slice_raw_shas"],
        "delivery_manifest_sha256": rec_obj["delivery_manifest_sha256"],
        "base_ckpt_sha256": rec_obj["base_ckpt_sha256"],
        "localrel_v3_sha256": rec_obj["localrel_v3_sha256"],
        "selection_v4_sha256": rec_obj["selection_v4_sha256"],
        "engine_script_sha256": engine_script_sha,
        "arms": {
            m: {
                "ss_sha256": rec_obj["arms"][m]["ss_sha256"],
                "zz_sha256": rec_obj["arms"][m]["zz_sha256"],
                "msa_tape_sha256": rec_obj["arms"][m]["msa_tape_sha256"],
                "msa_observed_cutoffs": rec_obj["arms"][m]["msa_observed_cutoffs"],
                "msa_rows_per_cycle": rec_obj["arms"][m]["msa_rows_per_cycle"],
                "post_subsample_prot_msa_shas": rec_obj["arms"][m]["post_subsample_prot_msa_shas"],
                "post_subsample_prot_del_val_shas": rec_obj["arms"][m]["post_subsample_prot_del_val_shas"],
                "post_subsample_prot_has_del_shas": rec_obj["arms"][m]["post_subsample_prot_has_del_shas"],
                "sets": {
                    sn: {
                        "seed": rec_obj["arms"][m]["sets"][sn]["seed"],
                        "pre_cpu_rng_sha256": rec_obj["arms"][m]["sets"][sn]["pre_cpu_rng_sha256"],
                        "pre_cuda_rng_sha256": rec_obj["arms"][m]["sets"][sn]["pre_cuda_rng_sha256"],
                        "pre_np_rng_sha256": rec_obj["arms"][m]["sets"][sn]["pre_np_rng_sha256"],
                        "post_cpu_rng_sha256": rec_obj["arms"][m]["sets"][sn]["post_cpu_rng_sha256"],
                        "post_cuda_rng_sha256": rec_obj["arms"][m]["sets"][sn]["post_cuda_rng_sha256"],
                        "post_np_rng_sha256": rec_obj["arms"][m]["sets"][sn]["post_np_rng_sha256"],
                        "aug_call_count": rec_obj["arms"][m]["sets"][sn]["aug_call_count"],
                        "step_trace_sha256": rec_obj["arms"][m]["sets"][sn]["step_trace_sha256"],
                        "full_rng_and_aug_trace_sha256": rec_obj["arms"][m]["sets"][sn]["full_rng_and_aug_trace_sha256"],
                        "confidence_tensor_shas": rec_obj["arms"][m]["sets"][sn]["confidence_tensor_shas"],
                        "raw_coords_f32_sha256": rec_obj["arms"][m]["sets"][sn]["raw_coords_f32_sha256"],
                        "lrel_coords_f64_sha256": rec_obj["arms"][m]["sets"][sn]["lrel_coords_f64_sha256"],
                        "per_slot_deterministic": [
                            {
                                "slot_idx": sa["slot_idx"],
                                "raw_exec_ok": sa["raw_exec_ok"],
                                "raw_rank_score": sa["raw_rank_score"],
                                "raw_confidence": sa["raw_confidence"],
                                "raw_coords_sha256": sa["raw_coords_sha256"],
                                "raw_geom": sa["raw_geom"],
                                "lrel_exec_ok": sa["lrel_exec_ok"],
                                "lrel_coords_f64_sha256": sa["lrel_coords_f64_sha256"],
                                "lrel_geom": sa["lrel_geom"],
                            }
                            for sa in rec_obj["arms"][m]["sets"][sn]["per_slot_audit"]
                        ],
                        "selection_raw": rec_obj["arms"][m]["sets"][sn]["selection_raw"],
                        "selection_lrel": rec_obj["arms"][m]["sets"][sn]["selection_lrel"],
                    }
                    for sn in LOCKED_SETS_2
                },
            }
            for m in ("M0", "M1")
        },
    }


def validate_mandatory_pilot_receipt_before_full_run(
    pilot_receipt_path: Optional[Path],
    expected_pilot_receipt_sha256: str,
    *,
    expected_pilot_target_id: str = LOCKED_PILOT_TARGET_ID,
    expected_engine_sha: str,
) -> Tuple[Dict[str, Any], str]:
    """Strict pre-load validator closing §284.2 #2: called BEFORE loading blind bundle or model weights!"""
    if expected_pilot_target_id != LOCKED_PILOT_TARGET_ID:
        raise IntegrityHardAbortError(f"ERR_PILOT_TARGET_MUST_BE_T09_GOT_{expected_pilot_target_id}")
    if pilot_receipt_path is None or (not pilot_receipt_path.is_file()):
        raise IntegrityHardAbortError("ERR_MANDATORY_PILOT_RECEIPT_MISSING")
    exp_sha = str(expected_pilot_receipt_sha256 or "").strip().lower()
    if not _RE_SHA64.match(exp_sha):
        raise IntegrityHardAbortError("ERR_EXPECTED_PILOT_RECEIPT_SHA256_NOT_64HEX")
    obs_sha = sha256_file(pilot_receipt_path)
    if obs_sha != exp_sha:
        raise IntegrityHardAbortError(f"ERR_PILOT_RECEIPT_SHA_MISMATCH_OBS_{obs_sha}_EXP_{exp_sha}")
    pdoc = json_loads_strict(pilot_receipt_path.read_text(encoding="utf-8"))
    if pdoc.get("schema") != "phase5_card6_gate3_h800_parity_pilot_v3":
        raise IntegrityHardAbortError("ERR_PILOT_RECEIPT_BAD_SCHEMA")
    if pdoc.get("PARITY_PILOT_V3_PASS") is not True:
        raise IntegrityHardAbortError("ERR_PILOT_RECEIPT_NOT_PASS")
    if pdoc.get("all_8_tensors_raw_bytes_sha_identical_run1_vs_run2") is not True:
        raise IntegrityHardAbortError("ERR_PILOT_RECEIPT_TENSOR_PARITY_FLAG_FALSE")
    if pdoc.get("run1_anchor_equals_run2_anchor") is not True:
        raise IntegrityHardAbortError("ERR_PILOT_RECEIPT_ANCHOR_PARITY_FLAG_FALSE")
    if pdoc.get("opaque_target_id") != LOCKED_PILOT_TARGET_ID:
        raise IntegrityHardAbortError(f"ERR_PILOT_OUTER_TID_{pdoc.get('opaque_target_id')}")
    anchor = pdoc.get("pilot_anchor")
    if not isinstance(anchor, dict) or anchor.get("opaque_target_id") != LOCKED_PILOT_TARGET_ID:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_NULL_OR_WRONG_TID")
    if anchor.get("delivery_manifest_sha256") != PINNED_DELIVERY_MANIFEST_SHA:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_MANIFEST_SHA")
    if anchor.get("base_ckpt_sha256") != PINNED_BASE_CKPT_SHA:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_CKPT_SHA")
    if anchor.get("localrel_v3_sha256") != PINNED_LOCALREL_V3_SHA:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_LOCALREL_SHA")
    if anchor.get("selection_v4_sha256") != PINNED_SEL_V4_SHA:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_SEL_SHA")
    if anchor.get("engine_script_sha256") != expected_engine_sha:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_ENGINE_SHA")
    calc_a_sha = sha256_bytes(json_dumps_strict(anchor).encode("utf-8"))
    if pdoc.get("pilot_anchor_sha256") != calc_a_sha:
        raise IntegrityHardAbortError("ERR_PILOT_ANCHOR_INNER_SHA")
    return anchor, obs_sha


def verify_blind_target_pair_consistency_v3(
    pt_path: Path, json_path: Path,
    *,
    expected_tid: str, expected_n_atoms: int, expected_n_tokens: int,
    expected_topo_sha: str, expected_active_st: str, expected_manifest_sha: str,
    expected_model_entry_33key_sha: str, topo: Dict[str, Any],
    lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any,
) -> Dict[str, Any]:
    rec = json_loads_strict(json_path.read_text(encoding="utf-8"))
    pt_file_sha = sha256_file(pt_path)
    js_file_sha = sha256_file(json_path)

    assert rec.get("contains_source_pdb_ids_or_dates_or_clusters") is False
    assert rec.get("opaque_target_id") == expected_tid
    assert type(rec.get("n_atoms")) is int and rec["n_atoms"] == expected_n_atoms == int(topo["n_atoms"])
    assert type(rec.get("n_tokens")) is int and rec["n_tokens"] == expected_n_tokens <= LOCKED_MAX_TOKENS
    assert rec.get("topology_sha256") == expected_topo_sha == topo["topology_sha256"]
    assert rec.get("target_m1_ge25_active_status") == expected_active_st
    assert rec.get("delivery_manifest_sha256") == expected_manifest_sha
    assert rec.get("model_entry_33key_summary_sha256") == expected_model_entry_33key_sha
    assert rec.get("base_ckpt_sha256") == PINNED_BASE_CKPT_SHA
    assert rec.get("localrel_v3_sha256") == PINNED_LOCALREL_V3_SHA
    assert rec.get("selection_v4_sha256") == PINNED_SEL_V4_SHA
    assert rec.get("coords_pt_sha256") == pt_file_sha, "ERR_EMBEDDED_PT_SHA_MISMATCH"

    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {"M0_RAW_u", "M0_RAW_v", "M0_LREL_u", "M0_LREL_v", "M1_RAW_u", "M1_RAW_v", "M1_LREL_u", "M1_LREL_v"}

    a0, a1 = rec["arms"]["M0"], rec["arms"]["M1"]
    assert a0["msa_observed_cutoffs"] == [LOCKED_EXPECTED_MSA_CUTOFF] * 10
    assert a1["msa_observed_cutoffs"] == [LOCKED_EXPECTED_MSA_CUTOFF] * 10
    assert a0["msa_tape_sha256"] == a1["msa_tape_sha256"]
    assert a0["post_subsample_prot_msa_shas"] == a1["post_subsample_prot_msa_shas"]
    assert a0["post_subsample_prot_del_val_shas"] == a1["post_subsample_prot_del_val_shas"]
    assert a0["post_subsample_prot_has_del_shas"] == a1["post_subsample_prot_has_del_shas"]

    for sn in LOCKED_SETS_2:
        assert a0["sets"][sn]["aug_call_count"] == 200 and a1["sets"][sn]["aug_call_count"] == 200
        for rk in ("pre_cpu_rng_sha256", "pre_cuda_rng_sha256", "pre_np_rng_sha256", "post_cpu_rng_sha256", "post_cuda_rng_sha256", "post_np_rng_sha256"):
            assert a0["sets"][sn][rk] == a1["sets"][sn][rk], f"ERR_SET_RNG_PARITY_{sn}_{rk}"
        assert a0["sets"][sn]["full_rng_and_aug_trace_sha256"] == a1["sets"][sn]["full_rng_and_aug_trace_sha256"]
        if expected_active_st == "PROVEN_INACTIVE":
            assert a0["ss_sha256"] == a1["ss_sha256"] and a0["zz_sha256"] == a1["zz_sha256"]
            assert a0["sets"][sn]["step_trace_sha256"] == a1["sets"][sn]["step_trace_sha256"]
            assert a0["sets"][sn]["confidence_tensor_shas"] == a1["sets"][sn]["confidence_tensor_shas"]
            assert sha256_tensor(payload[f"M0_RAW_{sn}"]) == sha256_tensor(payload[f"M1_RAW_{sn}"])
            assert sha256_tensor(payload[f"M0_LREL_{sn}"]) == sha256_tensor(payload[f"M1_LREL_{sn}"])
            assert a0["sets"][sn]["selection_raw"] == a1["sets"][sn]["selection_raw"]
            assert a0["sets"][sn]["selection_lrel"] == a1["sets"][sn]["selection_lrel"]
            for s_i in range(5):
                assert a0["sets"][sn]["per_slot_audit"][s_i]["raw_confidence"] == a1["sets"][sn]["per_slot_audit"][s_i]["raw_confidence"]
                assert a0["sets"][sn]["per_slot_audit"][s_i]["raw_rank_score"] == a1["sets"][sn]["per_slot_audit"][s_i]["raw_rank_score"]

    for m_tag in ("M0", "M1"):
        for s_name in LOCKED_SETS_2:
            raw_t = payload[f"{m_tag}_RAW_{s_name}"]
            lrel_t = payload[f"{m_tag}_LREL_{s_name}"]
            assert raw_t.dtype == torch.float32 and raw_t.shape == (5, expected_n_atoms, 3)
            assert lrel_t.dtype == torch.float64 and lrel_t.shape == (5, expected_n_atoms, 3)
            grec = rec["arms"][m_tag]["sets"][s_name]
            assert sha256_tensor(raw_t) == grec["raw_coords_f32_sha256"]
            assert sha256_tensor(lrel_t) == grec["lrel_coords_f64_sha256"]
            psa = grec["per_slot_audit"]
            assert type(psa) is list and len(psa) == 5, "ERR_PER_SLOT_AUDIT_LEN_NOT_5"
            assert [sa.get("slot_idx") for sa in psa] == [0, 1, 2, 3, 4], "ERR_SLOT_IDX_SEQUENCE"

            raw_slots: Dict[int, Dict[str, Any]] = {}
            lrel_slots: Dict[int, Dict[str, Any]] = {}
            for s in range(5):
                sa = psa[s]
                assert type(sa.get("slot_idx")) is int and sa["slot_idx"] == s
                raw_ok = sa.get("raw_exec_ok"); lrel_ok = sa.get("lrel_exec_ok")
                assert type(raw_ok) is bool and type(lrel_ok) is bool, "ERR_EXEC_OK_NOT_STRICT_BOOL"
                assert sha256_tensor(raw_t[s]) == sa["raw_coords_sha256"]
                assert sha256_tensor(lrel_t[s]) == sa["lrel_coords_f64_sha256"]
                conf_s = sa.get("raw_confidence")
                assert type(conf_s) is dict
                if raw_ok:
                    assert torch.isfinite(raw_t[s]).all()
                    assert sa.get("raw_rank_score") == conf_s.get("ranking_score"), "ERR_NESTED_RANK_SCORE_MISMATCH"
                    g_r = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(raw_t[s].numpy(), dtype=np.float64), topo)
                    assert g_r == sa.get("raw_geom"), f"ERR_RAW_GEOM_RECHECK_{m_tag}_{s_name}_s{s}"
                else:
                    assert sa.get("raw_geom") is None and sa.get("raw_rank_score") is None
                if lrel_ok:
                    assert raw_ok is True and torch.isfinite(lrel_t[s]).all()
                    g_l = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(lrel_t[s].numpy(), dtype=np.float64), topo)
                    assert g_l == sa.get("lrel_geom"), f"ERR_LREL_GEOM_RECHECK_{m_tag}_{s_name}_s{s}"
                else:
                    assert sa.get("lrel_geom") is None
                raw_slots[s] = {"exec_ok": raw_ok, "geom_feasible": (bool(sa["raw_geom"]["feasible"]) if raw_ok else None), "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": None}
                lrel_slots[s] = {"exec_ok": lrel_ok, "geom_feasible": (bool(sa["lrel_geom"]["feasible"]) if lrel_ok else None), "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": None}

            assert sel_v4_mod.select_top1_and_classify_arm_set_v4(raw_slots, raw_slot_records_by_idx=raw_slots, g0v3_mod=g0v3_mod) == grec["selection_raw"]
            assert sel_v4_mod.select_top1_and_classify_arm_set_v4(lrel_slots, raw_slot_records_by_idx=raw_slots, g0v3_mod=g0v3_mod) == grec["selection_lrel"]

    return {"pt_sha256": pt_file_sha, "json_sha256": js_file_sha, "verified": True}


def publish_target_atomic_commit_v3(
    tdir: Path,
    *,
    tid: str, n_atoms: int, n_tokens: int, topo: Dict[str, Any], active_st: str,
    manifest_sha: str, model_entry_33key_sha: str, coords_payload: Dict[str, torch.Tensor],
    target_json_obj: Dict[str, Any], lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any,
) -> Dict[str, Any]:
    tdir.mkdir(parents=True, exist_ok=True)
    pt_dst = tdir / f"{tid}_blind_coords_4arm_v3.pt"
    js_dst = tdir / f"{tid}_blind_lock_v3.json"
    cm_dst = tdir / f"COMMIT_{tid}.json"
    if any(p.exists() or p.is_symlink() for p in (pt_dst, js_dst, cm_dst)):
        raise RuntimeError(f"ERR_TARGET_OUT_ALREADY_EXISTS_{tid}")

    stage = Path(tempfile.mkdtemp(prefix=f".stage_{tid}_", dir=str(tdir)))
    linked: List[Path] = []
    try:
        st_pt = stage / pt_dst.name; st_js = stage / js_dst.name; st_cm = stage / cm_dst.name
        torch.save(coords_payload, st_pt)
        pt_sha = sha256_file(st_pt)
        target_json_obj["coords_pt_file"] = pt_dst.name
        target_json_obj["coords_pt_sha256"] = pt_sha
        st_js.write_text(json_dumps_strict(target_json_obj), encoding="utf-8")

        vchk = verify_blind_target_pair_consistency_v3(
            st_pt, st_js, expected_tid=tid, expected_n_atoms=n_atoms, expected_n_tokens=n_tokens,
            expected_topo_sha=topo["topology_sha256"], expected_active_st=active_st,
            expected_manifest_sha=manifest_sha, expected_model_entry_33key_sha=model_entry_33key_sha,
            topo=topo, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        commit_obj = {
            "schema": "phase5_card6_gate3b_target_commit_v3",
            "opaque_target_id": tid, "n_tokens": int(n_tokens), "n_atoms": int(n_atoms),
            "topology_sha256": topo["topology_sha256"],
            "model_entry_33key_summary_sha256": model_entry_33key_sha,
            "delivery_manifest_sha256": manifest_sha,
            "coords_pt_file": pt_dst.name, "coords_pt_sha256": vchk["pt_sha256"],
            "blind_lock_json_file": js_dst.name, "blind_lock_json_sha256": vchk["json_sha256"],
            "committed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        cm_raw = json_dumps_strict(commit_obj).encode("utf-8")
        json_loads_strict(cm_raw.decode("utf-8"))
        st_cm.write_bytes(cm_raw)
        cm_sha = sha256_bytes(cm_raw)
        assert sha256_file(st_cm) == cm_sha
        _fsync_dir(stage)

        os.link(st_pt, pt_dst); linked.append(pt_dst)
        os.link(st_js, js_dst); linked.append(js_dst)
        os.link(st_cm, cm_dst); linked.append(cm_dst)
        _fsync_dir(tdir)
        assert sha256_file(pt_dst) == vchk["pt_sha256"]
        assert sha256_file(js_dst) == vchk["json_sha256"]
        assert sha256_file(cm_dst) == cm_sha
        return {"commit_sha256": cm_sha, "pt_sha256": vchk["pt_sha256"], "json_sha256": vchk["json_sha256"]}
    except Exception:
        for lp in reversed(linked):
            lp.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def write_target_failure_receipt_v3(
    fail_dir: Path, *, tid: str, err: TargetStageFailure, raw_frozen_snapshot_sha: Optional[str],
) -> Tuple[Path, str]:
    """Persists sanitized E6 stage-failure receipt preserving any already-frozen RAW without COMMIT."""
    fail_dir.mkdir(parents=True, exist_ok=True)
    fp = fail_dir / f"FAILED_{tid}_v3.json"
    obj = {
        "schema": "phase5_card6_gate3b_target_failure_receipt_v3",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "opaque_target_id": tid,
        "disposition_on_abort": "UNEXECUTED_OR_PRE_SELECTION_FAILED",
        "failure_stage": err.stage,
        "unknown_reason": err.reason,
        "completed_groups": err.completed_groups,
        "completed_slots_by_group": err.completed_slots_by_group,
        "raw_frozen_first_snapshot_sha256": raw_frozen_snapshot_sha,
        "commit_published": False,
        "failed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    sha = write_json_strict_atomic(fp, obj)
    return fp, sha


# =============================================================================
# 6. SINGLE-TARGET PIPELINE (STRICT E6 CONTAINER + FREEZE-RAW-FIRST + FAIL RECEIPT)
# =============================================================================
def run_single_target_4arm_blind(
    *,
    v2: Any, cfg: Any, device: torch.device, mtgt: Dict[str, Any], bundle: Dict[str, Any],
    s2b_mod: Any, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any,
    lrel_workers: int = 5, raw_freeze_dir: Optional[Path] = None,
    _test_inject_pool_crash: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
    t_all0 = time.perf_counter()
    inp = build_and_verify_target_inputs_and_topology(mtgt=mtgt, bundle=bundle, s2b_mod=s2b_mod, lr_mod=lr_mod)
    tid = inp["tid"]
    n_atoms = inp["n_atoms"]
    active_st = inp["target_m1_ge25_active_status"]
    print(f"=== [{tid}] tok={inp['n_tokens']} atoms={n_atoms} active={active_st} ===", flush=True)

    completed_groups: List[str] = []
    completed_slots_by_group: Dict[str, List[int]] = {}
    raw_frozen_snapshot_sha: Optional[str] = None

    try:
        res_m0 = run_trunk_and_two_sets_raw(v2, cfg, inp["me0"], inp["tok_is_prot"], device, replay_tape=None)
        res_m1 = run_trunk_and_two_sets_raw(v2, cfg, inp["me1"], inp["tok_is_prot"], device, replay_tape=res_m0["msa_tape"])
    except IntegrityHardAbortError:
        raise
    except Exception as exc:
        raise TargetStageFailure(stage="RAW_INFERENCE", reason=type(exc).__name__, completed_groups=completed_groups, completed_slots_by_group=completed_slots_by_group) from exc

    # Validate & normalize all 4 groups into strict proven 5-slot containers BEFORE freezing RAW!
    norm_groups: Dict[Tuple[str, str], Tuple[Dict[int, Optional[np.ndarray]], Dict[int, Dict[str, Optional[float]]], torch.Tensor]] = {}
    for m_tag, m_res in (("M0", res_m0), ("M1", res_m1)):
        for sn in LOCKED_SETS_2:
            gkey = f"{m_tag}_{sn}"
            s_raw = m_res["sets"][sn]
            r_slots, c_slots, x_stack = _extract_proven_5slot_raw_and_conf(
                s_raw["x_raw_f32"], s_raw["confidence"], n_atoms, gkey, completed_groups, completed_slots_by_group,
            )
            norm_groups[(m_tag, sn)] = (r_slots, c_slots, x_stack)
            completed_groups.append(gkey)
            completed_slots_by_group[gkey] = [s for s in range(5) if r_slots[s] is not None]

    # Mandatory RNG + rigid-augmentation & PROVEN_INACTIVE integrity assertions (ALWAYS IntegrityHardAbortError!)
    for sn in LOCKED_SETS_2:
        if res_m0["sets"][sn]["full_rng_and_aug_trace_sha256"] != res_m1["sets"][sn]["full_rng_and_aug_trace_sha256"]:
            raise IntegrityHardAbortError(f"ERR_RNG_AUG_DRIFT_{tid}_{sn}")
        for rk in ("pre_cpu_rng_sha256", "pre_cuda_rng_sha256", "pre_np_rng_sha256", "post_cpu_rng_sha256", "post_cuda_rng_sha256", "post_np_rng_sha256"):
            if res_m0["sets"][sn][rk] != res_m1["sets"][sn][rk]:
                raise IntegrityHardAbortError(f"ERR_SET_RNG_DRIFT_{tid}_{sn}_{rk}")
        if active_st == "PROVEN_INACTIVE":
            if res_m0["ss_sha256"] != res_m1["ss_sha256"] or res_m0["zz_sha256"] != res_m1["zz_sha256"]:
                raise IntegrityHardAbortError(f"ERR_INACTIVE_TRUNK_DRIFT_{tid}")
            if sha256_tensor(norm_groups[("M0", sn)][2]) != sha256_tensor(norm_groups[("M1", sn)][2]):
                raise IntegrityHardAbortError(f"ERR_INACTIVE_RAW_COORDS_DRIFT_{tid}_{sn}")
            if res_m0["sets"][sn]["step_trace_sha256"] != res_m1["sets"][sn]["step_trace_sha256"]:
                raise IntegrityHardAbortError(f"ERR_INACTIVE_STEP_TRACE_DRIFT_{tid}_{sn}")
            if res_m0["sets"][sn]["confidence_tensor_shas"] != res_m1["sets"][sn]["confidence_tensor_shas"]:
                raise IntegrityHardAbortError(f"ERR_INACTIVE_CONF_LOGITS_DRIFT_{tid}_{sn}")
            if norm_groups[("M0", sn)][1] != norm_groups[("M1", sn)][1]:
                raise IntegrityHardAbortError(f"ERR_INACTIVE_CONF_SCORES_DRIFT_{tid}_{sn}")

    # Freeze RAW snapshot on disk FIRST BEFORE running any LocalRel v3 worker!
    if raw_freeze_dir is not None:
        raw_freeze_dir.mkdir(parents=True, exist_ok=True)
        raw_pt = raw_freeze_dir / f"{tid}_raw_frozen_first_v3.pt"
        raw_js = raw_freeze_dir / f"{tid}_raw_frozen_first_v3.json"
        raw_payload = {f"{m}_RAW_{sn}": norm_groups[(m, sn)][2] for m in ("M0", "M1") for sn in LOCKED_SETS_2}
        torch.save(raw_payload, raw_pt)
        raw_frozen_snapshot_sha = sha256_file(raw_pt)
        raw_meta = {
            "opaque_target_id": tid, "raw_pt_sha256": raw_frozen_snapshot_sha,
            "frozen_before_localrel_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "completed_groups": completed_groups,
            "completed_slots_by_group": completed_slots_by_group,
            "arms": {
                m: {
                    "ss_sha256": (res_m0 if m == "M0" else res_m1)["ss_sha256"],
                    "zz_sha256": (res_m0 if m == "M0" else res_m1)["zz_sha256"],
                    "msa_tape_sha256": (res_m0 if m == "M0" else res_m1)["msa_tape_sha256"],
                    "sets": {
                        sn: {
                            "raw_coords_f32_sha256": sha256_tensor(norm_groups[(m, sn)][2]),
                            "full_rng_and_aug_trace_sha256": (res_m0 if m == "M0" else res_m1)["sets"][sn]["full_rng_and_aug_trace_sha256"],
                            "confidence_tensor_shas": (res_m0 if m == "M0" else res_m1)["sets"][sn]["confidence_tensor_shas"],
                            "confidence_by_slot": {str(k): v for k, v in norm_groups[(m, sn)][1].items()},
                        }
                        for sn in LOCKED_SETS_2
                    },
                }
                for m in ("M0", "M1")
            },
        }
        write_json_strict_atomic(raw_js, raw_meta)

    # 2. Run blind single-slot LocalRel v3 v3 independently on every frozen x_raw slot!
    coords_payload: Dict[str, torch.Tensor] = {}
    arms_out: Dict[str, Any] = {}
    for m_tag, m_res in (("M0", res_m0), ("M1", res_m1)):
        sets_aud: Dict[str, Any] = {}
        for sn in LOCKED_SETS_2:
            s_raw = m_res["sets"][sn]
            r_slots, c_slots, x_stack = norm_groups[(m_tag, sn)]
            try:
                lr_out = run_blind_localrel_and_select_for_set(
                    raw_slots_present=r_slots, raw_confidence_by_slot=c_slots,
                    topo=inp["topo"], g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lr_mod=lr_mod,
                    n_workers=lrel_workers,
                    _test_inject_pool_crash=(_test_inject_pool_crash and m_tag == "M0" and sn == "u"),
                )
            except TargetStageFailure as tsf:
                tsf.completed_groups = list(completed_groups)
                tsf.completed_slots_by_group = {k: list(v) for k, v in completed_slots_by_group.items()}
                raise
            if lr_out["raw_coords_f32_sha256"] != sha256_tensor(x_stack):
                raise IntegrityHardAbortError(f"ERR_RAW_STACK_MUTATED_{tid}_{m_tag}_{sn}")
            coords_payload[f"{m_tag}_RAW_{sn}"] = lr_out["x_raw_f32_5"]
            coords_payload[f"{m_tag}_LREL_{sn}"] = lr_out["x_lrel_f64_5"]
            sets_aud[sn] = {
                "seed": s_raw["seed"], "diff_s": s_raw["diff_s"], "lrel_wall_s": lr_out["lrel_wall_s"],
                "vram_diff": s_raw["vram_diff"], "vram_after_conf": s_raw["vram_after_conf"],
                "pre_cpu_rng_sha256": s_raw["pre_cpu_rng_sha256"], "pre_cuda_rng_sha256": s_raw["pre_cuda_rng_sha256"], "pre_np_rng_sha256": s_raw["pre_np_rng_sha256"],
                "post_cpu_rng_sha256": s_raw["post_cpu_rng_sha256"], "post_cuda_rng_sha256": s_raw["post_cuda_rng_sha256"], "post_np_rng_sha256": s_raw["post_np_rng_sha256"],
                "aug_call_count": s_raw["aug_call_count"],
                "step_trace_sha256": s_raw["step_trace_sha256"],
                "full_rng_and_aug_trace_sha256": s_raw["full_rng_and_aug_trace_sha256"],
                "confidence_tensor_shas": s_raw["confidence_tensor_shas"],
                "raw_coords_f32_sha256": lr_out["raw_coords_f32_sha256"],
                "lrel_coords_f64_sha256": lr_out["lrel_coords_f64_sha256"],
                "per_slot_audit": lr_out["per_slot_audit"],
                "selection_raw": lr_out["selection_raw"],
                "selection_lrel": lr_out["selection_lrel"],
            }
            print(
                f"  [{tid} {m_tag} {sn}] diff={s_raw['diff_s']}s lrel={lr_out['lrel_wall_s']}s "
                f"RAW={lr_out['selection_raw']['disposition']}(slot={lr_out['selection_raw']['selected_slot']}) "
                f"LREL={lr_out['selection_lrel']['disposition']}(slot={lr_out['selection_lrel']['selected_slot']})",
                flush=True,
            )
        arms_out[m_tag] = {
            "trunk_s": m_res["trunk_s"], "vram_trunk": m_res["vram_trunk"],
            "derived_feature_keys": m_res["derived_feature_keys"],
            "msa_tape_sha256": m_res["msa_tape_sha256"],
            "msa_observed_cutoffs": m_res["msa_observed_cutoffs"],
            "msa_rows_per_cycle": m_res["msa_rows_per_cycle"],
            "post_subsample_prot_msa_shas": m_res["post_subsample_prot_msa_shas"],
            "post_subsample_prot_del_val_shas": m_res["post_subsample_prot_del_val_shas"],
            "post_subsample_prot_has_del_shas": m_res["post_subsample_prot_has_del_shas"],
            "ss_sha256": m_res["ss_sha256"], "zz_sha256": m_res["zz_sha256"],
            "sets": sets_aud,
        }

    if active_st == "PROVEN_INACTIVE":
        for sn in LOCKED_SETS_2:
            if (
                arms_out["M0"]["sets"][sn]["lrel_coords_f64_sha256"] != arms_out["M1"]["sets"][sn]["lrel_coords_f64_sha256"]
                or arms_out["M0"]["sets"][sn]["selection_raw"] != arms_out["M1"]["sets"][sn]["selection_raw"]
                or arms_out["M0"]["sets"][sn]["selection_lrel"] != arms_out["M1"]["sets"][sn]["selection_lrel"]
            ):
                raise IntegrityHardAbortError(f"ERR_INACTIVE_LREL_OR_SEL_DRIFT_{tid}_{sn}")

    rec_obj = {
        "schema": "phase5_card6_gate3b_target_blind_lock_v3",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "evaluation_state": "BLIND_PREDICTION_LOCKED_PENDING_GATE3C_REF_EVAL",
        "opaque_target_id": tid, "n_tokens": inp["n_tokens"], "n_atoms": n_atoms,
        "target_m1_ge25_active_status": active_st,
        "prot_msa_5slice_raw_shas": inp["prot_msa_5slice_raw_shas"],
        "model_entry_33key_summary_sha256": inp["model_entry_33key_summary_sha256"],
        "topology_sha256": inp["topo"]["topology_sha256"],
        "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
        "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA,
        "selection_v4_sha256": PINNED_SEL_V4_SHA,
        "delivery_manifest_sha256": bundle["manifest_sha256"],
        "raw_frozen_first_snapshot_sha256": raw_frozen_snapshot_sha,
        "total_target_wall_s": round(time.perf_counter() - t_all0, 3),
        "coords_pt_file": None, "coords_pt_sha256": None,
        "arms": arms_out,
    }
    return coords_payload, rec_obj, inp


# =============================================================================
# 7. CPU UNIT TEST (FULL SINGLE-TARGET E6 & PILOT-BINDING COUNTEREXAMPLES!)
# =============================================================================
def run_cpu_unit_test(out_dir: Path, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any) -> Dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_CPU_UNIT_TEST_MUST_HIDE_CUDA")
    from protenix.model import utils as ptx_utils
    from protenix.utils.seed import seed_everything

    engine_sha = sha256_file(Path(__file__).resolve())

    # 1. 200-step real `centre_random_augmentation` + 1 extra np.random.random() before step 11 -> 189 steps caught!
    def _run_200step_aug_sim(seed: int, inject_step: Optional[int]) -> Tuple[str, List[str]]:
        seed_everything(seed, deterministic=True)
        obs = ReadOnlyAugmentationAndDiffusionObserver(lambda **kw: kw["x_noisy"], device=torch.device("cpu"))
        x = torch.zeros((5, 4, 3), dtype=torch.float32)
        with obs.intercept_uniform_random_rotation():
            for st in range(200):
                if inject_step is not None and st == inject_step:
                    _ = np.random.random()
                x = ptx_utils.centre_random_augmentation(x_input_coords=x, N_sample=1).squeeze(dim=-3)
                obs(x_noisy=x, t_hat_noise_level=torch.tensor([1.0]))
        return obs.full_rng_and_aug_trace_sha256(), [r["rot_matrix_raw_sha256"] for r in obs.aug_records]

    tr_a, rots_a = _run_200step_aug_sim(101, None)
    tr_b, rots_b = _run_200step_aug_sim(101, None)
    tr_d, rots_d = _run_200step_aug_sim(101, 11)
    assert tr_a == tr_b and rots_a == rots_b
    aug_189_caught = (tr_a != tr_d and rots_a[:11] == rots_d[:11] and sum(1 for i in range(200) if rots_a[i] != rots_d[i]) == 189)
    assert aug_189_caught is True

    # 2. Signed-zero raw-byte distinction
    assert sha256_tensor(torch.tensor([0.0], dtype=torch.float32)) != sha256_tensor(torch.tensor([-0.0], dtype=torch.float32))

    # 3. Single-target driver tests closing ALL §284.2 #1 & #2 counterexamples!
    base_coords, meta, bonds, exp_seqs = g0v3_mod._build_independently_feasible_synthetic_rnp(lr_mod)
    topo = lr_mod.build_canonical_topology_v3(
        **meta, ccd_bonds_array=bonds, require_terminal_caps=True,
        expected_chain_specs={"A": ("PROT", 4), "B": ("RNA", 2)}, expected_chain_sequences=exp_seqs,
    )
    x5 = np.stack([base_coords.astype(np.float32) for _ in range(5)], axis=0)
    oxt_idx = [i for i, a in enumerate(topo["atom_names"]) if a == "OXT"][0]
    x5[0, oxt_idx, 0] += 4.5
    conf5 = [{"ranking_score": 0.90 - 0.05 * s, "has_clash": 0.0, "ptm": 0.8, "plddt": 85.0, "iptm": 0.75} for s in range(5)]

    fake_inp = {
        "tid": "T09", "n_tokens": 6, "n_atoms": int(topo["n_atoms"]),
        "tok_is_rna": torch.tensor([False, False, False, False, True, True]),
        "tok_is_prot": torch.tensor([True, True, True, True, False, False]),
        "me0": {}, "me1": {}, "topo": topo, "atom_array": None,
        "target_m1_ge25_active_status": "PROVEN_INACTIVE",
        "prot_msa_5slice_raw_shas": {k: "a" * 64 for k in MODEL_ENTRY_MSA_KEYS},
        "model_entry_33key_summary_sha256": "9" * 64,
    }
    fake_bundle = {"manifest_sha256": PINNED_DELIVERY_MANIFEST_SHA}

    def _make_fake_trunk_out(raw_u: Any, conf_u: Any) -> Dict[str, Any]:
        return {
            "trunk_s": 0.1, "vram_trunk": {}, "derived_feature_keys": ["relp"],
            "msa_tape": None, "msa_tape_sha256": "a" * 64, "msa_observed_cutoffs": [16384] * 10,
            "msa_rows_per_cycle": [10] * 10,
            "post_subsample_prot_msa_shas": ["b" * 64] * 10,
            "post_subsample_prot_del_val_shas": ["c" * 64] * 10,
            "post_subsample_prot_has_del_shas": ["d" * 64] * 10,
            "ss_sha256": "e" * 64, "zz_sha256": "f" * 64,
            "sets": {
                sn: {
                    "seed": LOCKED_SET_SEEDS[sn], "x_raw_f32": copy.deepcopy(raw_u),
                    "coords_sha256": "0" * 64, "diff_s": 0.1, "vram_diff": {}, "vram_after_conf": {},
                    "pre_cpu_rng_sha256": "1" * 64, "pre_cuda_rng_sha256": "2" * 64, "pre_np_rng_sha256": "3" * 64,
                    "post_cpu_rng_sha256": "4" * 64, "post_cuda_rng_sha256": "5" * 64, "post_np_rng_sha256": "6" * 64,
                    "aug_call_count": 200, "step_trace_sha256": "7" * 64, "full_rng_and_aug_trace_sha256": "8" * 64,
                    "confidence": copy.deepcopy(conf_u),
                    "confidence_tensor_shas": {"plddt_logits_sha256": "a" * 64, "pae_logits_sha256": "b" * 64, "pde_logits_sha256": "c" * 64},
                }
                for sn in LOCKED_SETS_2
            },
        }

    td = Path(tempfile.mkdtemp(prefix="c6_g3v3_ut_"))
    try:
        # 3a. Single-target (5, 5) clean run -> passes paired reload + atomic commit!
        with patch.object(sys.modules[__name__], "build_and_verify_target_inputs_and_topology", return_value=fake_inp), patch.object(
            sys.modules[__name__], "run_trunk_and_two_sets_raw", side_effect=lambda *a, **kw: _make_fake_trunk_out(torch.from_numpy(x5.copy()), conf5)
        ):
            cp_ok, rec_ok, _ = run_single_target_4arm_blind(
                v2=None, cfg=None, device=torch.device("cpu"), mtgt={"opaque_target_id": "T09"}, bundle=fake_bundle,
                s2b_mod=None, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=2, raw_freeze_dir=td / "rf_ok",
            )
            pub_ok = publish_target_atomic_commit_v3(
                td / "T09_ok", tid="T09", n_atoms=topo["n_atoms"], n_tokens=6, topo=topo, active_st="PROVEN_INACTIVE",
                manifest_sha=PINNED_DELIVERY_MANIFEST_SHA, model_entry_33key_sha="9" * 64,
                coords_payload=cp_ok, target_json_obj=copy.deepcopy(rec_ok), lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
            )
            assert (td / "T09_ok" / "COMMIT_T09.json").is_file() and pub_ok["commit_sha256"]

        # 3b. Single-target §284.2 #1: (4, 4) and (0, 0) shape violation -> TargetStageFailure + FAILED receipt (ZERO IndexError, ZERO COMMIT!)
        shape_fail_receipts: Dict[str, bool] = {}
        for label, bad_raw, bad_conf in (
            ("4x4_shape", torch.from_numpy(x5[:4].copy()), conf5[:4]),
            ("0x0_shape", torch.zeros((0, topo["n_atoms"], 3), dtype=torch.float32), []),
        ):
            with patch.object(sys.modules[__name__], "build_and_verify_target_inputs_and_topology", return_value=fake_inp), patch.object(
                sys.modules[__name__], "run_trunk_and_two_sets_raw", side_effect=lambda *a, **kw: _make_fake_trunk_out(bad_raw, bad_conf)
            ):
                caught = False
                try:
                    run_single_target_4arm_blind(
                        v2=None, cfg=None, device=torch.device("cpu"), mtgt={"opaque_target_id": "T09"}, bundle=fake_bundle,
                        s2b_mod=None, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=1, raw_freeze_dir=td / f"rf_{label}",
                    )
                except TargetStageFailure as tsf:
                    fp_f, _ = write_target_failure_receipt_v3(td / f"fail_{label}", tid="T09", err=tsf, raw_frozen_snapshot_sha=None)
                    fd_obj = json_loads_strict(fp_f.read_text(encoding="utf-8"))
                    caught = (fd_obj["failure_stage"] == "RAW_SHAPE_CONTRACT" and fd_obj["commit_published"] is False and not (td / f"fail_{label}" / "COMMIT_T09.json").exists())
                shape_fail_receipts[label] = caught
        assert all(shape_fail_receipts.values()), f"Shape fail receipts failed: {shape_fail_receipts}"

        # 3c. Single-target §284.2 #1: (5, 4) missing confidence on slot 4 -> preserves all 5 valid RAW geoms, E6 FEASIBLE_RANK_SCORE_NONFINITE!
        with patch.object(sys.modules[__name__], "build_and_verify_target_inputs_and_topology", return_value=fake_inp), patch.object(
            sys.modules[__name__], "run_trunk_and_two_sets_raw", side_effect=lambda *a, **kw: _make_fake_trunk_out(torch.from_numpy(x5.copy()), conf5[:4])
        ):
            cp_54, rec_54, _ = run_single_target_4arm_blind(
                v2=None, cfg=None, device=torch.device("cpu"), mtgt={"opaque_target_id": "T09"}, bundle=fake_bundle,
                s2b_mod=None, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=1, raw_freeze_dir=td / "rf_54",
            )
            single_54_e6_ok = (
                rec_54["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_exec_ok"] is True
                and rec_54["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_geom"]["feasible"] is True
                and rec_54["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_rank_score"] is None
                and rec_54["arms"]["M0"]["sets"]["u"]["selection_raw"]["disposition"] == "FEASIBLE_RANK_SCORE_NONFINITE"
                and rec_54["arms"]["M0"]["sets"]["u"]["selection_lrel"]["disposition"] == "FEASIBLE_RANK_SCORE_NONFINITE"
            )
            assert single_54_e6_ok is True
            publish_target_atomic_commit_v3(
                td / "T09_54", tid="T09", n_atoms=topo["n_atoms"], n_tokens=6, topo=topo, active_st="PROVEN_INACTIVE",
                manifest_sha=PINNED_DELIVERY_MANIFEST_SHA, model_entry_33key_sha="9" * 64,
                coords_payload=cp_54, target_json_obj=copy.deepcopy(rec_54), lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
            )

        # 3d. Single-target §284.2 #1: Proven slot-indexed dict {1,2,3,4} (slot 0 absent) -> PARTIAL_CANDIDATES_MISSING!
        with patch.object(sys.modules[__name__], "build_and_verify_target_inputs_and_topology", return_value=fake_inp), patch.object(
            sys.modules[__name__], "run_trunk_and_two_sets_raw", side_effect=lambda *a, **kw: _make_fake_trunk_out({s: x5[s].copy() for s in (1, 2, 3, 4)}, {s: conf5[s] for s in (1, 2, 3, 4)})
        ):
            cp_p4, rec_p4, _ = run_single_target_4arm_blind(
                v2=None, cfg=None, device=torch.device("cpu"), mtgt={"opaque_target_id": "T09"}, bundle=fake_bundle,
                s2b_mod=None, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=1, raw_freeze_dir=td / "rf_p4",
            )
            proven_4slot_e6_ok = (
                rec_p4["arms"]["M0"]["sets"]["u"]["per_slot_audit"][0]["raw_exec_ok"] is False
                and rec_p4["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_exec_ok"] is True
                and rec_p4["arms"]["M0"]["sets"]["u"]["selection_raw"]["disposition"] == "PARTIAL_CANDIDATES_MISSING"
                and rec_p4["arms"]["M0"]["sets"]["u"]["selection_lrel"]["disposition"] == "PARTIAL_CANDIDATES_MISSING"
            )
            assert proven_4slot_e6_ok is True
            publish_target_atomic_commit_v3(
                td / "T09_p4", tid="T09", n_atoms=topo["n_atoms"], n_tokens=6, topo=topo, active_st="PROVEN_INACTIVE",
                manifest_sha=PINNED_DELIVERY_MANIFEST_SHA, model_entry_33key_sha="9" * 64,
                coords_payload=cp_p4, target_json_obj=copy.deepcopy(rec_p4), lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
            )

        # 3e. Single-target §284.2 #1: ProcessPoolExecutor crash -> frozen RAW preserved on disk + FAILED receipt (ZERO COMMIT)!
        rf_pool = td / "rf_pool"
        with patch.object(sys.modules[__name__], "build_and_verify_target_inputs_and_topology", return_value=fake_inp), patch.object(
            sys.modules[__name__], "run_trunk_and_two_sets_raw", side_effect=lambda *a, **kw: _make_fake_trunk_out(torch.from_numpy(x5.copy()), conf5)
        ):
            pool_crash_caught = False
            try:
                run_single_target_4arm_blind(
                    v2=None, cfg=None, device=torch.device("cpu"), mtgt={"opaque_target_id": "T09"}, bundle=fake_bundle,
                    s2b_mod=None, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=2,
                    raw_freeze_dir=rf_pool, _test_inject_pool_crash=True,
                )
            except TargetStageFailure as tsf:
                raw_pt_p = rf_pool / "T09_raw_frozen_first_v3.pt"
                fp_p, _ = write_target_failure_receipt_v3(td / "fail_pool", tid="T09", err=tsf, raw_frozen_snapshot_sha=sha256_file(raw_pt_p))
                fd_p = json_loads_strict(fp_p.read_text(encoding="utf-8"))
                pool_crash_caught = (
                    raw_pt_p.is_file() and fd_p["failure_stage"] == "LREL_POOL_CRASH"
                    and fd_p["completed_groups"] == ["M0_u", "M0_v", "M1_u", "M1_v"]
                    and fd_p["raw_frozen_first_snapshot_sha256"] == sha256_file(raw_pt_p)
                    and fd_p["commit_published"] is False
                )
            assert pool_crash_caught is True

        # 4. §284.2 #2: Mandatory T09 pilot binding & slot-4 non-selected score mutation caught by `_extract_pilot_anchor_v3`!
        anc1 = _extract_pilot_anchor_v3(rec_ok, engine_sha)
        rec_slot4_mut = copy.deepcopy(rec_ok)
        # Mutate ONLY non-selected slot 4's raw_rank_score & raw_confidence["ranking_score"] (selection & logits unchanged!)
        rec_slot4_mut["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_rank_score"] = 0.001
        rec_slot4_mut["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_confidence"]["ranking_score"] = 0.001
        anc_mut = _extract_pilot_anchor_v3(rec_slot4_mut, engine_sha)
        slot4_score_mut_caught_by_anchor = (anc1 != anc_mut)
        assert slot4_score_mut_caught_by_anchor is True

        # Valid pilot receipt vs missing / bad SHA / wrong target (T01) / null anchor ALL rejected!
        p_ok = td / "pilot_ok.json"
        p_ok_obj = {
            "schema": "phase5_card6_gate3_h800_parity_pilot_v3", "opaque_target_id": "T09",
            "PARITY_PILOT_V3_PASS": True, "all_8_tensors_raw_bytes_sha_identical_run1_vs_run2": True,
            "run1_anchor_equals_run2_anchor": True, "pilot_anchor": anc1,
            "pilot_anchor_sha256": sha256_bytes(json_dumps_strict(anc1).encode("utf-8")),
        }
        p_ok_sha = write_json_strict_atomic(p_ok, p_ok_obj)
        v_anc, v_sha = validate_mandatory_pilot_receipt_before_full_run(p_ok, p_ok_sha, expected_engine_sha=engine_sha)
        assert v_anc == anc1 and v_sha == p_ok_sha

        pilot_guards: Dict[str, bool] = {}
        for gname, fn in [
            ("missing_receipt", lambda: validate_mandatory_pilot_receipt_before_full_run(None, p_ok_sha, expected_engine_sha=engine_sha)),
            ("wrong_external_sha", lambda: validate_mandatory_pilot_receipt_before_full_run(p_ok, "0" * 64, expected_engine_sha=engine_sha)),
            ("non_t09_target", lambda: validate_mandatory_pilot_receipt_before_full_run(p_ok, p_ok_sha, expected_pilot_target_id="T01", expected_engine_sha=engine_sha)),
        ]:
            try:
                fn()
                pilot_guards[gname] = False
            except IntegrityHardAbortError:
                pilot_guards[gname] = True
        p_null = td / "pilot_null.json"
        p_null_obj = dict(p_ok_obj, pilot_anchor=None)
        p_null_sha = write_json_strict_atomic(p_null, p_null_obj)
        try:
            validate_mandatory_pilot_receipt_before_full_run(p_null, p_null_sha, expected_engine_sha=engine_sha)
            pilot_guards["null_anchor"] = False
        except IntegrityHardAbortError:
            pilot_guards["null_anchor"] = True
        assert all(pilot_guards.values()), f"Pilot guard miss: {pilot_guards}"
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # 5. v4 Bit-exact FP32 Transition & TriangleAttention chunking equivalence on deterministic CPU
    from protenix.model.modules.primitives import Transition
    from protenix.model.triangular.triangular import TriangleAttention
    torch.manual_seed(77)
    tr_m = Transition(c_in=16, n=4).eval()
    x_tr = torch.randn(1024, 1024, 16, dtype=torch.float32)  # 1,048,576 rows -> triggers chunk_num=8!
    with torch.no_grad():
        y_orig = tr_m(x_tr)
        with _chunked_fp32_transition_ctx():
            y_ch8 = tr_m(x_tr)
    transition_chunk8_bit_exact = bool(torch.equal(y_orig, y_ch8))
    assert transition_chunk8_bit_exact, "ERR_TRANSITION_CHUNK8_NOT_BIT_EXACT"

    x_tr16 = torch.randn(1450, 1450, 8, dtype=torch.float32)  # 2,102,500 rows -> triggers chunk_num=16!
    tr_m16 = Transition(c_in=8, n=4).eval()
    with torch.no_grad():
        y16_orig = tr_m16(x_tr16)
        with _chunked_fp32_transition_ctx():
            y16_ch = tr_m16(x_tr16)
    transition_chunk16_bit_exact = bool(torch.equal(y16_orig, y16_ch))
    assert transition_chunk16_bit_exact, "ERR_TRANSITION_CHUNK16_NOT_BIT_EXACT"

    ta_m = TriangleAttention(c_in=16, c_hidden=4, no_heads=4).eval()
    z_ta = torch.randn(48, 48, 16, dtype=torch.float32)
    with torch.no_grad():
        o_none = ta_m(z_ta, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False)
        o_32 = ta_m(z_ta, mask=None, chunk_size=32, triangle_attention="torch", inplace_safe=False)
        o_16 = ta_m(z_ta, mask=None, chunk_size=16, triangle_attention="torch", inplace_safe=False)
    tri_att_chunk_bit_exact = bool(torch.equal(o_none, o_32) and torch.equal(o_none, o_16))
    assert tri_att_chunk_bit_exact, "ERR_TRI_ATT_CHUNK_NOT_BIT_EXACT"

    res = {
        "schema": "phase5_card6_gate3_v4_cpu_unit_test",
        "evaluation_state": "NOT_YET_EXECUTED",
        "aug_200step_189step_np_drift_caught": aug_189_caught,
        "signed_zero_raw_byte_sha_distinguished": True,
        "single_target_shape_4x4_and_0x0_fail_receipts": shape_fail_receipts,
        "single_target_5x4_missing_score_e6_nonfinite_rank": single_54_e6_ok,
        "single_target_proven_4slot_dict_partial": proven_4slot_e6_ok,
        "single_target_pool_crash_preserves_raw_and_writes_fail_receipt": pool_crash_caught,
        "pilot_anchor_catches_nonselected_slot4_score_mutation": slot4_score_mut_caught_by_anchor,
        "mandatory_t09_pilot_binding_guards": pilot_guards,
        "v4_transition_chunk8_bit_exact_fp32": transition_chunk8_bit_exact,
        "v4_transition_chunk16_bit_exact_fp32": transition_chunk16_bit_exact,
        "v4_tri_att_chunk_32_16_bit_exact_fp32": tri_att_chunk_bit_exact,
        "ALL_CARD6_GATE3_V4_CPU_UNIT_TEST_PASS": True,
    }
    out_p = out_dir / "card6_gate3_v4_cpu_unit_test_nobody.json"
    sha = write_json_strict_atomic(out_p, res)
    return {"PASS": True, "out_path": str(out_p), "sha256": sha}


# =============================================================================
# 8. H800 PARITY PILOT (FIX RUN #1 ANCHOR FIRST -> REPLAY RUN #2) & BOUND FULL RUN
# =============================================================================
def run_h800_parity_pilot(
    target_id: str, out_dir: Path, s2b_mod: Any, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any, lrel_workers: int,
) -> Dict[str, Any]:
    if target_id != LOCKED_PILOT_TARGET_ID:
        raise IntegrityHardAbortError(f"ERR_PILOT_TARGET_MUST_BE_T09_GOT_{target_id}")
    if not torch.cuda.is_available():
        raise RuntimeError("ERR_CUDA_REQUIRED_FOR_H800_PILOT")
    if any(out_dir.iterdir()):
        raise RuntimeError("ERR_PILOT_OUT_DIR_MUST_BE_EMPTY")

    engine_sha = sha256_file(Path(__file__).resolve())
    device = torch.device("cuda:0")
    bundle = load_blind_delivery_bundle()
    mtgt = [t for t in bundle["blind_mv"]["targets"] if t["opaque_target_id"] == target_id][0]
    v2, cfg = build_raw_protenix_v2_host(device)

    # Run #1 FIRST -> fix Run #1 complete deterministic anchor & SHA BEFORE starting Run #2!
    cp1, r1, _ = run_single_target_4arm_blind(
        v2=v2, cfg=cfg, device=device, mtgt=mtgt, bundle=bundle,
        s2b_mod=s2b_mod, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=lrel_workers,
    )
    a1 = _extract_pilot_anchor_v3(r1, engine_sha)
    a1_sha = sha256_bytes(json_dumps_strict(a1).encode("utf-8"))
    cp1_shas = {k: sha256_tensor(cp1[k]) for k in sorted(cp1.keys())}

    # Run #2 read-only replay -> compare strictly against Run #1 fixed raw-byte SHAs & anchor!
    cp2, r2, _ = run_single_target_4arm_blind(
        v2=v2, cfg=cfg, device=device, mtgt=mtgt, bundle=bundle,
        s2b_mod=s2b_mod, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lrel_workers=lrel_workers,
    )
    cp2_shas = {k: sha256_tensor(cp2[k]) for k in sorted(cp2.keys())}
    if cp1_shas != cp2_shas:
        raise IntegrityHardAbortError("ERR_H800_PILOT_RAW_BYTE_TENSOR_PARITY_MISMATCH")
    a2 = _extract_pilot_anchor_v3(r2, engine_sha)
    a2_sha = sha256_bytes(json_dumps_strict(a2).encode("utf-8"))
    if a1 != a2 or a1_sha != a2_sha:
        raise IntegrityHardAbortError("ERR_H800_PILOT_ANCHOR_MISMATCH")

    pilot_obj = {
        "schema": "phase5_card6_gate3_h800_parity_pilot_v3",
        "binding_rule": "READ_ONLY_PARITY_RECEIPT_MANDATORY_EXTERNAL_SHA_BOUND_TO_OFFICIAL_FULL_BATCH_T09",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "opaque_target_id": target_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "all_8_tensors_raw_bytes_sha_identical_run1_vs_run2": True,
        "run1_anchor_equals_run2_anchor": True,
        "run1_wall_s": r1["total_target_wall_s"],
        "run2_wall_s": r2["total_target_wall_s"],
        "pilot_anchor_sha256": a1_sha,
        "pilot_anchor": a1,
        "PARITY_PILOT_V3_PASS": True,
    }
    out_p = out_dir / f"card6_gate3_h800_parity_pilot_{target_id}_v3_nobody.json"
    sha = write_json_strict_atomic(out_p, pilot_obj)
    return {"PARITY_PILOT_V3_PASS": True, "out_path": str(out_p), "sha256": sha, "pilot_anchor_sha256": a1_sha}


def run_full_c6_1_blind(
    out_dir: Path,
    s2b_mod: Any, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any,
    lrel_workers: int,
    bind_pilot_receipt: Path,
    expected_pilot_receipt_sha256: str,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("ERR_CUDA_REQUIRED_FOR_FULL_RUN")
    if any(out_dir.iterdir()):
        raise RuntimeError("ERR_FULL_RUN_OUT_DIR_MUST_BE_EMPTY_NO_CROSS_RUN_REUSE")

    engine_sha = sha256_file(Path(__file__).resolve())
    # Mandatory external-SHA T09 pilot validation BEFORE loading blind bundle or model weights (§284.2 #2)!
    pilot_anchor, pilot_receipt_sha = validate_mandatory_pilot_receipt_before_full_run(
        bind_pilot_receipt, expected_pilot_receipt_sha256,
        expected_pilot_target_id=LOCKED_PILOT_TARGET_ID, expected_engine_sha=engine_sha,
    )

    device = torch.device("cuda:0")
    bundle = load_blind_delivery_bundle()
    v2, cfg = build_raw_protenix_v2_host(device)

    this_run_commits: Dict[str, Dict[str, Any]] = {}
    this_run_inps: Dict[str, Dict[str, Any]] = {}
    pilot_binding_verified = False

    for mtgt in bundle["blind_mv"]["targets"]:
        tid = mtgt["opaque_target_id"]
        tdir = out_dir / tid
        raw_freeze_stage = out_dir / f".raw_freeze_{tid}"
        try:
            cpay, rec_obj, inp = run_single_target_4arm_blind(
                v2=v2, cfg=cfg, device=device, mtgt=mtgt, bundle=bundle,
                s2b_mod=s2b_mod, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
                lrel_workers=lrel_workers, raw_freeze_dir=raw_freeze_stage,
            )
            if tid == LOCKED_PILOT_TARGET_ID:
                obs_anc = _extract_pilot_anchor_v3(rec_obj, engine_sha)
                if obs_anc != pilot_anchor:
                    raise IntegrityHardAbortError(f"ERR_PILOT_TO_PROD_BINDING_MISMATCH_{tid}")
                pilot_binding_verified = True
                print(f"  [PILOT BINDING] {tid} official production run matches frozen pilot receipt 100% bit-for-bit!", flush=True)

            pub = publish_target_atomic_commit_v3(
                tdir, tid=tid, n_atoms=inp["n_atoms"], n_tokens=inp["n_tokens"],
                topo=inp["topo"], active_st=inp["target_m1_ge25_active_status"],
                manifest_sha=bundle["manifest_sha256"],
                model_entry_33key_sha=inp["model_entry_33key_summary_sha256"],
                coords_payload=cpay, target_json_obj=rec_obj,
                lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
            )
            this_run_commits[tid] = pub
            this_run_inps[tid] = inp
        except TargetStageFailure as tsf:
            raw_pt_p = raw_freeze_stage / f"{tid}_raw_frozen_first_v3.pt"
            r_sha = sha256_file(raw_pt_p) if raw_pt_p.is_file() else None
            write_target_failure_receipt_v3(tdir, tid=tid, err=tsf, raw_frozen_snapshot_sha=r_sha)
            raise
        finally:
            if (tdir / f"COMMIT_{tid}.json").is_file():
                shutil.rmtree(raw_freeze_stage, ignore_errors=True)

    if not pilot_binding_verified:
        raise IntegrityHardAbortError("ERR_MANDATORY_T09_PILOT_BINDING_NOT_VERIFIED")

    master_targets: List[Dict[str, Any]] = []
    for mtgt in bundle["blind_mv"]["targets"]:
        tid = mtgt["opaque_target_id"]
        inp = this_run_inps[tid]
        pub = this_run_commits[tid]
        tdir = out_dir / tid
        cm_path = tdir / f"COMMIT_{tid}.json"
        pt_path = tdir / f"{tid}_blind_coords_4arm_v3.pt"
        js_path = tdir / f"{tid}_blind_lock_v3.json"
        assert sha256_file(cm_path) == pub["commit_sha256"]
        cm = json_loads_strict(cm_path.read_text(encoding="utf-8"))
        vchk = verify_blind_target_pair_consistency_v3(
            pt_path, js_path, expected_tid=tid, expected_n_atoms=inp["n_atoms"], expected_n_tokens=inp["n_tokens"],
            expected_topo_sha=inp["topo"]["topology_sha256"], expected_active_st=inp["target_m1_ge25_active_status"],
            expected_manifest_sha=bundle["manifest_sha256"],
            expected_model_entry_33key_sha=inp["model_entry_33key_summary_sha256"],
            topo=inp["topo"], lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        assert vchk["pt_sha256"] == cm["coords_pt_sha256"] == pub["pt_sha256"]
        assert vchk["json_sha256"] == cm["blind_lock_json_sha256"] == pub["json_sha256"]
        trec = json_loads_strict(js_path.read_text(encoding="utf-8"))
        master_targets.append({
            "opaque_target_id": tid, "commit_file": f"{tid}/COMMIT_{tid}.json", "commit_sha256": pub["commit_sha256"],
            "coords_pt_relpath": f"{tid}/{pt_path.name}", "coords_pt_sha256": pub["pt_sha256"],
            "blind_lock_json_relpath": f"{tid}/{js_path.name}", "blind_lock_json_sha256": pub["json_sha256"],
            "n_tokens": trec["n_tokens"], "n_atoms": trec["n_atoms"],
            "target_m1_ge25_active_status": trec["target_m1_ge25_active_status"],
            "topology_sha256": trec["topology_sha256"], "total_target_wall_s": trec["total_target_wall_s"],
            "blind_delivery_summary": {
                m: {
                    sn: {
                        "RAW": trec["arms"][m]["sets"][sn]["selection_raw"]["disposition"],
                        "RAW_slot": trec["arms"][m]["sets"][sn]["selection_raw"]["selected_slot"],
                        "LREL": trec["arms"][m]["sets"][sn]["selection_lrel"]["disposition"],
                        "LREL_slot": trec["arms"][m]["sets"][sn]["selection_lrel"]["selected_slot"],
                    }
                    for sn in LOCKED_SETS_2
                }
                for m in ("M0", "M1")
            },
        })

    master_obj = {
        "schema": "phase5_card6_gate3b_c6_1_master_blind_lock_v3",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "evaluation_state": "BLIND_PREDICTION_LOCKED_PENDING_GATE3C_REF_EVAL",
        "gpu_name": torch.cuda.get_device_name(0),
        "engine_script_sha256": engine_sha,
        "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
        "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA,
        "selection_v4_sha256": PINNED_SEL_V4_SHA,
        "delivery_manifest_sha256": bundle["manifest_sha256"],
        "bound_pilot_target_id": LOCKED_PILOT_TARGET_ID,
        "bound_pilot_receipt_sha256": pilot_receipt_sha,
        "bound_pilot_binding_verified": True,
        "n_targets": len(master_targets),
        "targets": master_targets,
    }
    out_p = out_dir / "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json"
    sha = write_json_strict_atomic(out_p, master_obj)
    return {"FULL_C6_1_BLIND_LOCK_V3_OK": True, "n_targets": len(master_targets), "master_sha256": sha}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu_unit_test", action="store_true")
    ap.add_argument("--parity_pilot_h800", action="store_true")
    ap.add_argument("--run_full_c6_1_blind", action="store_true")
    ap.add_argument("--target_id", type=str, default=LOCKED_PILOT_TARGET_ID)
    ap.add_argument("--lrel_workers", type=int, default=5)
    ap.add_argument("--bind_pilot_receipt", type=str, default="")
    ap.add_argument("--expected_pilot_receipt_sha256", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    n_modes = sum(bool(x) for x in (args.cpu_unit_test, args.parity_pilot_h800, args.run_full_c6_1_blind))
    if n_modes != 1:
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")

    lr_mod = load_verified_mod(PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA, "c6_lr_v3")
    g0v3_mod = load_verified_mod(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "c6_g0_v3")
    sel_v4_mod = load_verified_mod(PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA, "c6_sel_v4")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cpu_unit_test:
        if any(out_dir.iterdir()):
            raise RuntimeError("ERR_OUT_DIR_MUST_BE_EMPTY")
        print(json.dumps(run_cpu_unit_test(out_dir, lr_mod, g0v3_mod, sel_v4_mod), indent=2))
        return

    s2b_mod = load_verified_mod(PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA, "c6_s2b_v2")
    if args.parity_pilot_h800:
        print(json.dumps(run_h800_parity_pilot(args.target_id, out_dir, s2b_mod, lr_mod, g0v3_mod, sel_v4_mod, args.lrel_workers), indent=2))
        return
    if not args.bind_pilot_receipt or not args.expected_pilot_receipt_sha256:
        raise IntegrityHardAbortError("ERR_MANDATORY_BIND_PILOT_ARGS_REQUIRED")
    print(json.dumps(run_full_c6_1_blind(
        out_dir, s2b_mod, lr_mod, g0v3_mod, sel_v4_mod, args.lrel_workers,
        bind_pilot_receipt=Path(args.bind_pilot_receipt),
        expected_pilot_receipt_sha256=args.expected_pilot_receipt_sha256,
    ), indent=2))


if __name__ == "__main__":
    main()
