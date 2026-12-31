#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 3C Single-Shot Locked Reference & Held-Out `half_map_2`
Evaluator & Pre-Locked Statistical Adjudicator (`v1`)
(Implements 100% of `PHASE6_CARD7_PRELOCK_V1_3.md` Sections 3.1, 3.3 & 4!)

Strict Pre-Locked Invariants:
  1. **Non-Overridable Global Single-Exec Lock (`O_CREAT | O_EXCL` + Atomic `os.replace`)**:
     - Production CLI (`--mode eval_locked_once`) accepts ZERO path override for
       `FIXED_GLOBAL_SINGLE_EXEC_LEDGER`; permanently blocks repeat execution after completion OR failure.
  2. **Zero-Refit Held-Out `half_map_2` `RSCC_free` & Local RNA-Mask `RSCC_free_RNA`**:
     - Unseals `TXX_heldout_half2.map.gz` strictly AFTER verifying frozen blind-lock & Gate 2 sealed SHA-256;
     - Checks raw voxel non-identicality vs `work_half1` (explicitly noting voxel difference NEVER proves
       statistical half-map independence; any identicality/integrity failure retains target in cohort with
       `independent_density_claim_allowed = False`);
     - Resamples `half_map_2` onto the EXACT committed `(eval_grid_affine_idx_to_world, eval_grid_shape_xyz)`
       from Gate 3B (`run_postgen_working_map_eval_registration`) and evaluates frozen coordinates at the
       EXACT committed `(c_complex, R_eval, t_eval, sigma_eval_A, eval_mask_threshold_frac)` with **ZERO REFIT**!
     - Local RNA mask uses frozen `card7_edm_5arm_runner_core_v3.compute_masked_local_cc` (undefined denom
       returns `INDETERMINATE_UNDEFINED_DENOM, cc=None`, NEVER `0.0`!).
  3. **Sole Primary Confirmatory Adjudication (`A3 vs A1` on `Y_prim_fixed_slot`)**:
     - Calls frozen `card7_edm_5arm_runner_core_v3` (`af9d1412...`) verbatim: fixed-slot `S-A`, technical-failure
       priority (`INDETERMINATE/?`, NEVER scored!), exact two-sided binomial sign test (`alpha=0.05`, `m>=6`,
       `w>l`, ZERO Wilcoxon!), full-enrolled robust confirmation requiring **ALL independent completions** to
       pass, plus separate linked-fallback sensitivity analysis.
  4. **Specificity Guard, Exploratory Necessary Escalation (`A4 vs A3`, `A4 vs A2`) & Counterfactual Identity**:
     - Labels specificity `UNIDENTIFIED_A3_MISMAP_COLLAPSED_TO_A1` when `A3_mismap` collapses via 100% abstention;
     - NO naive independent sign p-value across derangement rows; isolates `A3_mismap_forced` with exact
       forceable denominator & `disclosed_rule_change_warning = True`;
     - `A4 vs A3` strictly necessary exploratory condition (NEVER automatically authorizes `PF/VJP/SDEdit`!),
       ties/`?` never positive; counterfactual `C - B = (C - R) + (R - B)` strictly additive on common valid
       delivered set (NEVER dividing by `C - B` and NEVER claiming causal fraction!).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import affine_transform

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

CARD7_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose")
FIXED_GLOBAL_SINGLE_EXEC_LEDGER = CARD7_DIR / "card7_gate3c_global_single_exec_ledger_v1.json"

PINNED_RELPOSE_V3_PY = CARD7_DIR / "rnp_cryoem_relpose_v3.py"
PINNED_RELPOSE_V3_SHA256 = "7baa105c02f60121770fe4cb46e910933c76d13038da78a86c79257bc39bc13b"

PINNED_REALMAP_V3_PY = CARD7_DIR / "rnp_cryoem_relpose_realmap_v3.py"
PINNED_REALMAP_V3_SHA256 = "5c7274d184abedd29e0510bf47970585662e664022934d25694051c407179224"

PINNED_CORE_V3_PY = CARD7_DIR / "card7_edm_5arm_runner_core_v3.py"
PINNED_CORE_V3_SHA256 = "af9d14124e8c35e9ebfccf918c36214f271dee47ba87186f69ed88cc9638350d"

NINE_CELL_KEYS: Tuple[str, ...] = ("00", "01", "10", "11", "0?", "1?", "?0", "?1", "??")
FIVE_ARMS: Tuple[str, ...] = ("A1", "A2", "A3", "A3_mismap", "A4")


class Gate3CCard7Error(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_offline_network_block() -> None:
    class _BlockedSocket:
        def __init__(self, *args, **kwargs):
            raise Gate3CCard7Error("ERR_NETWORK_BLOCKED_IN_OFFLINE_EVAL")

    def _blocked_fn(*args, **kwargs):
        raise Gate3CCard7Error("ERR_NETWORK_BLOCKED_IN_OFFLINE_EVAL")

    socket.socket = _BlockedSocket  # type: ignore[assignment]
    socket.create_connection = _blocked_fn  # type: ignore[assignment]


def _load_pinned_mod(path: Path, expected_sha: str, name: str) -> Any:
    if sha256_file(path) != expected_sha.lower():
        raise Gate3CCard7Error(f"ERR_PINNED_SHA_MISMATCH_{name}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise Gate3CCard7Error(f"ERR_PINNED_IMPORT_{name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def acquire_single_exec_lock_strict(lock_path: Path, init_state: Dict[str, Any]) -> None:
    """Atomic O_CREAT | O_EXCL single-execution lock — permanently fails on any repeat attempt!"""
    payload = (json.dumps(init_state, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise Gate3CCard7Error(f"ERR_GLOBAL_SINGLE_EXEC_LOCK_ALREADY_EXISTS: {lock_path}") from exc
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_update_json_lock(lock_path: Path, state: Dict[str, Any]) -> None:
    tmp_p = lock_path.with_suffix(lock_path.suffix + ".tmp")
    data = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_p, lock_path)


def resample_half2_to_committed_eval_grid(
    vol_h2: Any,
    eval_grid_affine_idx_to_world: np.ndarray,
    eval_grid_shape_xyz: Tuple[int, int, int],
) -> np.ndarray:
    """
    Resamples held-out `half_map_2` onto the EXACT committed Gate 3B evaluation grid (`shape`,
    `affine_idx_to_world`) with constant background median fill (ZERO refit, ZERO `nearest` blow-up!).
    """
    A_eval = np.asarray(eval_grid_affine_idx_to_world, dtype=np.float64)
    if A_eval.shape != (4, 4):
        raise Gate3CCard7Error(f"ERR_BAD_EVAL_AFFINE_SHAPE: {A_eval.shape}")
    # Map target eval-grid index -> world -> source h2 voxel index: M = A_h2_inv @ A_eval
    M = np.asarray(vol_h2.affine_world_to_idx, dtype=np.float64) @ A_eval
    mat = M[:3, :3]
    off = M[:3, 3]
    v_h2 = np.asarray(vol_h2.vol_xyz, dtype=np.float64)
    if not np.isfinite(v_h2).all():
        raise Gate3CCard7Error("ERR_HELDOUT_HALF2_NONFINITE_VOXELS")
    # Constant border background median (matches realmap_v3 anti-aliased boundary convention!)
    b_vals = np.concatenate([
        v_h2[0, :, :].ravel(), v_h2[-1, :, :].ravel(),
        v_h2[:, 0, :].ravel(), v_h2[:, -1, :].ravel(),
        v_h2[:, :, 0].ravel(), v_h2[:, :, -1].ravel(),
    ])
    cval = float(np.median(b_vals))
    return affine_transform(
        v_h2, matrix=mat, offset=off,
        output_shape=tuple(int(x) for x in eval_grid_shape_xyz),
        order=1, mode="constant", cval=cval,
    ).astype(np.float64)


def audit_half1_vs_half2_unseal_integrity(
    work_h1_path: Path,
    heldout_h2_path: Path,
    *,
    expected_h2_raw_sha256: str,
    mrc_mod: Any,
    origin_policy: str = "strict_declared",
) -> Tuple[Optional[Any], Dict[str, Any]]:
    """
    Executes strictly inside single-shot Gate 3C unseal!
    Verifies sealed raw SHA-256, decompressed finiteness, and voxel non-identicality vs `work_half1`.
    Explicitly discloses that voxel non-identicality NEVER proves statistical half-map independence!
    """
    actual_sha = sha256_file(heldout_h2_path)
    if actual_sha != expected_h2_raw_sha256.lower():
        return None, {
            "integrity_ok": False,
            "independent_density_claim_allowed": False,
            "reason": "ERR_SEALED_HALF2_SHA_MISMATCH",
            "expected_sha256": expected_h2_raw_sha256.lower(),
            "actual_sha256": actual_sha,
            "disclosure": "Voxel non-identicality never proves statistical half-map independence.",
        }
    try:
        v1 = mrc_mod.load_mrc_file(work_h1_path, origin_policy=origin_policy)
        v2 = mrc_mod.load_mrc_file(heldout_h2_path, origin_policy=origin_policy)
    except Exception as exc:
        return None, {
            "integrity_ok": False,
            "independent_density_claim_allowed": False,
            "reason": f"ERR_HALFMAP_UNSEAL_LOAD_FAIL:{exc}",
            "disclosure": "Voxel non-identicality never proves statistical half-map independence.",
        }

    a1 = np.asarray(v1.vol_xyz, dtype=np.float64)
    a2 = np.asarray(v2.vol_xyz, dtype=np.float64)
    if (not np.isfinite(a2).all()) or float(np.std(a2)) <= 1e-30:
        return None, {
            "integrity_ok": False,
            "independent_density_claim_allowed": False,
            "reason": "ERR_HELDOUT_HALF2_NONFINITE_OR_CONSTANT",
            "disclosure": "Voxel non-identicality never proves statistical half-map independence.",
        }

    same_shape = (a1.shape == a2.shape)
    if same_shape:
        max_abs_diff = float(np.max(np.abs(a1 - a2)))
        s1, s2 = float(np.std(a1)), float(np.std(a2))
        if s1 > 1e-30 and s2 > 1e-30:
            raw_cc = float(np.mean(((a1 - np.mean(a1)) / s1) * ((a2 - np.mean(a2)) / s2)))
        else:
            raw_cc = float("nan")
        identical_flag = (max_abs_diff <= 1e-6) or (math.isfinite(raw_cc) and raw_cc >= 0.9999)
    else:
        max_abs_diff = None
        raw_cc = None
        identical_flag = False

    if identical_flag:
        return v2, {
            "integrity_ok": False,
            "independent_density_claim_allowed": False,
            "reason": "HALF1_AND_HALF2_VOXELS_IDENTICAL_OR_DUPLICATE",
            "same_shape": same_shape,
            "max_abs_diff": max_abs_diff,
            "raw_h1_h2_pearson_cc": round(raw_cc, 6) if (raw_cc is not None and math.isfinite(raw_cc)) else None,
            "disclosure": "Target retained in locked cohort with zero independent-density claim. Voxel non-identicality never proves statistical half-map independence.",
        }

    return v2, {
        "integrity_ok": True,
        "independent_density_claim_allowed": True,
        "reason": "OK_VOXEL_NONIDENTICAL_UNSEAL_PASSED",
        "same_shape": same_shape,
        "max_abs_diff": round(max_abs_diff, 6) if max_abs_diff is not None else None,
        "raw_h1_h2_pearson_cc": round(raw_cc, 6) if (raw_cc is not None and math.isfinite(raw_cc)) else None,
        "disclosure": "Voxel non-identicality passes basic integrity ONLY and NEVER proves statistical half-map independence.",
    }


def evaluate_zero_refit_heldout_rscc_free(
    final_coords: np.ndarray,
    all_elements: Sequence[str],
    all_chain_ids: Sequence[str],
    all_res_ids: Sequence[int],
    rna_atom_mask: np.ndarray,
    committed_eval_reg: Dict[str, Any],
    vol_h2: Any,
    *,
    rel_mod: Any,
    mrc_mod: Any,
    core_mod: Any,
) -> Dict[str, Any]:
    """
    Zero-refit held-out `half_map_2` evaluation strictly using the Gate 3B committed pose
    `(c_complex, R_eval, t_eval)`, grid `(eval_grid_affine_idx_to_world, eval_grid_shape_xyz)`,
    `sigma_eval_A`, and `eval_mask_threshold_frac` (ZERO optimization on `half_map_2`!).
    """
    if not committed_eval_reg.get("ok"):
        return {"ok": False, "reason": "COMMITTED_EVAL_REG_NOT_OK", "rscc_free_global": None, "rscc_free_local_rna": None}

    raw_arr = np.asarray(final_coords)
    actual_sha = sha256_bytes(raw_arr.tobytes())
    if actual_sha != str(committed_eval_reg.get("frozen_coords_sha256")):
        raise Gate3CCard7Error("ERR_EVAL_FROZEN_COORDS_SHA_DRIFT")

    pts = raw_arr.astype(np.float64, copy=False)
    n_at = len(pts)
    r_mask = np.asarray(rna_atom_mask, dtype=bool)
    pair_to_gid: Dict[Tuple[str, int], int] = {}
    unique_gids: List[int] = []
    for ch, rid in zip(all_chain_ids, all_res_ids):
        key = (str(ch), int(rid))
        if key not in pair_to_gid:
            pair_to_gid[key] = len(pair_to_gid)
        unique_gids.append(pair_to_gid[key])

    A_eval = np.asarray(committed_eval_reg["eval_grid_affine_idx_to_world"], dtype=np.float64)
    shape_xyz = tuple(int(x) for x in committed_eval_reg["eval_grid_shape_xyz"])
    h2_eval = resample_half2_to_committed_eval_grid(vol_h2, A_eval, shape_xyz)

    # Reconstruct exact eval axes from committed orthogonal affine
    orig = A_eval[:3, 3]
    dx, dy, dz = float(A_eval[0, 0]), float(A_eval[1, 1]), float(A_eval[2, 2])
    gx = orig[0] + np.arange(shape_xyz[0], dtype=np.float64) * dx
    gy = orig[1] + np.arange(shape_xyz[1], dtype=np.float64) * dy
    gz = orig[2] + np.arange(shape_xyz[2], dtype=np.float64) * dz

    c_complex = np.asarray(committed_eval_reg["c_complex"], dtype=np.float64)
    R_eval = np.asarray(committed_eval_reg["R_eval"], dtype=np.float64)
    t_eval = np.asarray(committed_eval_reg["t_eval"], dtype=np.float64)
    sigma_eval = float(committed_eval_reg["sigma_eval_A"])
    thr_frac = float(committed_eval_reg["eval_mask_threshold_frac"])
    min_vox = int(committed_eval_reg.get("eval_mask_min_voxels", 8))

    beads, weights = mrc_mod.project_atomic_beads(pts, all_elements, group_ids=unique_gids)
    fitted = (beads - c_complex[None, :]) @ R_eval.T + t_eval[None, :]
    rho_complex = rel_mod.splat_gaussian_grid(fitted, weights, gx, gy, gz, sigma=sigma_eval)

    r_els_sub = [all_elements[i] for i in range(n_at) if r_mask[i]]
    r_gids_sub = [unique_gids[i] for i in range(n_at) if r_mask[i]]
    rna_beads, rna_w = mrc_mod.project_atomic_beads(pts[r_mask], r_els_sub, group_ids=r_gids_sub)
    fitted_rna = (rna_beads - c_complex[None, :]) @ R_eval.T + t_eval[None, :]
    rho_rna = rel_mod.splat_gaussian_grid(fitted_rna, rna_w, gx, gy, gz, sigma=sigma_eval)

    h2_std_val = float(np.std(h2_eval))
    if not np.isfinite(h2_eval).all() or h2_std_val <= 1e-30:
        return {
            "ok": False, "reason": "INDETERMINATE_HELDOUT_H2_DEGENERATE_ON_EVAL_GRID",
            "rscc_free_global": None,
            "rscc_free_local_rna": {"status": "INDETERMINATE_UNDEFINED_DENOM", "reason": "h2_zero_std", "n_vox": 0, "cc": None},
        }
    h2_std = (h2_eval - float(np.mean(h2_eval))) / h2_std_val

    rscc_glob = float(rel_mod.pearson_cc(rho_complex, h2_std))
    local_rna = core_mod.compute_masked_local_cc(
        rho_complex, h2_std, rho_rna, threshold_frac=thr_frac, min_voxels=min_vox
    )
    # Zero-refit linear amplitude transfer MSE using committed (a_work, b_work) from half1 ONLY!
    a_w = float(committed_eval_reg["work_half1_nnls_a_std"])
    b_w = float(committed_eval_reg["work_half1_nnls_b_std"])
    pred_std_zero_refit = a_w * rho_complex + b_w
    mse_zero_refit = float(np.mean((pred_std_zero_refit - h2_std) ** 2))
    r2_zero_refit = 1.0 - mse_zero_refit  # since var(h2_std) == 1.0 exactly!

    return {
        "ok": True,
        "zero_refit_verified": True,
        "frozen_coords_sha256": actual_sha,
        "rscc_free_global": round(rscc_glob, 6),
        "rscc_free_local_rna": local_rna,
        "zero_refit_transfer_r2_on_std_h2": round(r2_zero_refit, 6),
    }


def _cell_key(a: Optional[int], b: Optional[int]) -> str:
    sa = "?" if a is None else str(a)
    sb = "?" if b is None else str(b)
    return sa + sb


def build_9cell_table(pairs: Sequence[Tuple[Optional[int], Optional[int]]]) -> Dict[str, int]:
    c = Counter(_cell_key(a, b) for a, b in pairs)
    return {k: int(c.get(k, 0)) for k in NINE_CELL_KEYS}


def summarize_paired_continuous_delivered_only(
    vals_a: Sequence[Optional[float]],
    vals_b: Sequence[Optional[float]],
) -> Dict[str, Any]:
    """Paired continuous contrast strictly on common valid delivered targets (NEVER imputes ? as 0.0!)."""
    diffs: List[float] = []
    a_valid: List[float] = []
    b_valid: List[float] = []
    n_b_gt_a = 0
    n_a_gt_b = 0
    n_ties = 0
    for va, vb in zip(vals_a, vals_b):
        if va is None or vb is None:
            continue
        fa, fb = float(va), float(vb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            continue
        a_valid.append(fa); b_valid.append(fb)
        d = fb - fa
        diffs.append(d)
        if fb > fa:
            n_b_gt_a += 1
        elif fa > fb:
            n_a_gt_b += 1
        else:
            n_ties += 1
    if not diffs:
        return {
            "n_paired_valid": 0, "n_total": len(vals_a),
            "mean_a": None, "mean_b": None, "mean_delta_b_minus_a": None,
            "median_delta_b_minus_a": None, "n_b_gt_a": 0, "n_a_gt_b": 0, "n_ties": 0,
        }
    return {
        "n_paired_valid": len(diffs),
        "n_total": len(vals_a),
        "mean_a": round(float(np.mean(a_valid)), 6),
        "mean_b": round(float(np.mean(b_valid)), 6),
        "mean_delta_b_minus_a": round(float(np.mean(diffs)), 6),
        "median_delta_b_minus_a": round(float(np.median(diffs)), 6),
        "n_b_gt_a": n_b_gt_a,
        "n_a_gt_b": n_a_gt_b,
        "n_ties": n_ties,
    }


def compute_counterfactual_additive_identity(
    vals_B: Sequence[Optional[float]],
    vals_R: Sequence[Optional[float]],
    vals_C: Sequence[Optional[float]],
    *,
    metric_name: str,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §4.2.4 descriptive algebraic identity `C - B = (C - R) + (R - B)` on the common
    valid delivered set on the same metric scale. NEVER divides by `C - B`, NEVER claims causal fraction!
    """
    c_minus_b: List[float] = []
    c_minus_r: List[float] = []
    r_minus_b: List[float] = []
    max_ident_err = 0.0
    for b, r, c in zip(vals_B, vals_R, vals_C):
        if b is None or r is None or c is None:
            continue
        fb, fr, fc = float(b), float(r), float(c)
        if not (math.isfinite(fb) and math.isfinite(fr) and math.isfinite(fc)):
            continue
        d_cb = fc - fb
        d_cr = fc - fr
        d_rb = fr - fb
        max_ident_err = max(max_ident_err, abs(d_cb - (d_cr + d_rb)))
        c_minus_b.append(d_cb); c_minus_r.append(d_cr); r_minus_b.append(d_rb)

    if not c_minus_b:
        return {
            "metric": metric_name, "n_common_valid": 0, "n_total": len(vals_B),
            "mean_C_minus_B": None, "mean_C_minus_R": None, "mean_R_minus_B": None,
            "max_algebraic_identity_err": None,
            "scope_note": "DESCRIPTIVE_ALGEBRAIC_IDENTITY_ONLY_NO_CAUSAL_FRACTION_NO_RATIO_DIVISION",
        }
    return {
        "metric": metric_name,
        "n_common_valid": len(c_minus_b),
        "n_total": len(vals_B),
        "mean_C_minus_B": round(float(np.mean(c_minus_b)), 6),
        "mean_C_minus_R": round(float(np.mean(c_minus_r)), 6),
        "mean_R_minus_B": round(float(np.mean(r_minus_b)), 6),
        "max_algebraic_identity_err": float(max_ident_err),
        "scope_note": "DESCRIPTIVE_ALGEBRAIC_IDENTITY_ONLY_NO_CAUSAL_FRACTION_NO_RATIO_DIVISION",
    }


def adjudicate_card7_cohort_results(
    target_records: Sequence[Dict[str, Any]],
    *,
    core_mod: Any,
    alpha: float = 0.05,
    min_nonzero_m: int = 6,
) -> Dict[str, Any]:
    """
    Complete Pre-Lock v1.3 §4 cohort-level statistical reducer over per-target evaluated records!
    Each `target_record` provides per-set (`u`, `v`) fixed-slot `s*` status, per-arm `J_set`,
    `pr_dockq_unrounded`, `tech_failure`, `a3_linked_fallback_eligible`, `a3_mismap_collapsed_to_a1`,
    `a3_mismap_forced_status`, held-out `rscc_free_global`, `rscc_free_local_rna`, and optional
    `A4_rigid_counterfactual` metrics.
    """
    n_fam = len(target_records)
    per_target_out: List[Dict[str, Any]] = []

    pairs_a1_a3: List[Tuple[Optional[int], Optional[int]]] = []
    linked_a1_a3: List[bool] = []
    pairs_a3_mis: List[Tuple[Optional[int], Optional[int]]] = []
    pairs_a3_a2: List[Tuple[Optional[int], Optional[int]]] = []
    pairs_a3_a4: List[Tuple[Optional[int], Optional[int]]] = []
    pairs_a2_a4: List[Tuple[Optional[int], Optional[int]]] = []

    # Delivered-only continuous arrays (target-level average over u,v only when BOTH sets delivered & valid!)
    dq_by_arm: Dict[str, List[Optional[float]]] = {a: [] for a in (*FIVE_ARMS, "A4_rigid_cf")}
    rscc_by_arm: Dict[str, List[Optional[float]]] = {a: [] for a in (*FIVE_ARMS, "A4_rigid_cf")}
    rscc_rna_by_arm: Dict[str, List[Optional[float]]] = {a: [] for a in (*FIVE_ARMS, "A4_rigid_cf")}

    n_mismap_collapsed_all_sets = 0
    n_forced_forceable = 0
    n_forced_total = 0

    for trec in target_records:
        tid = str(trec["target_id"])
        arm_target_j: Dict[str, str] = {}
        arm_target_y: Dict[str, Optional[int]] = {}
        arm_set_jy: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for arm in FIVE_ARMS:
            arm_set_jy[arm] = {}
            for sn in ("u", "v"):
                sd = trec["sets"][sn]
                s_def = bool(sd["fixed_slot_defined"])
                ad = sd["arms"][arm]
                j_s, y_s = core_mod.eval_set_j_and_y(
                    s_def,
                    str(ad["j_state"]),
                    ad.get("pr_dockq_unrounded"),
                    tech_failure=bool(ad.get("tech_failure", False)),
                )
                arm_set_jy[arm][sn] = {"J_set": j_s, "Y_set": y_s, "tech_failure": bool(ad.get("tech_failure", False))}
            arm_target_j[arm] = core_mod.conjoin_3val_j(arm_set_jy[arm]["u"]["J_set"], arm_set_jy[arm]["v"]["J_set"])
            arm_target_y[arm] = core_mod.conjoin_3val_y(arm_set_jy[arm]["u"]["Y_set"], arm_set_jy[arm]["v"]["Y_set"])

        # Linked fallback eligibility strictly requires BOTH sets u and v proven byte-identical non-tech fallback
        # AND both target-level Y sides identical (either both None or both equal int) — NEVER one-sided unknown!
        u_a3 = trec["sets"]["u"]["arms"]["A3"]
        v_a3 = trec["sets"]["v"]["arms"]["A3"]
        both_sets_linked = bool(u_a3.get("linked_fallback_eligible", False)) and bool(v_a3.get("linked_fallback_eligible", False))
        ya1, ya3 = arm_target_y["A1"], arm_target_y["A3"]
        is_valid_linked = both_sets_linked and ((ya1 is None and ya3 is None) or (ya1 is not None and ya3 is not None and ya1 == ya3))

        pairs_a1_a3.append((ya1, ya3))
        linked_a1_a3.append(is_valid_linked)
        pairs_a3_mis.append((arm_target_y["A3_mismap"], ya3))
        pairs_a3_a2.append((arm_target_y["A2"], ya3))
        pairs_a3_a4.append((ya3, arm_target_y["A4"]))
        pairs_a2_a4.append((arm_target_y["A2"], arm_target_y["A4"]))

        if (
            bool(trec["sets"]["u"]["arms"]["A3_mismap"].get("collapsed_to_a1", False))
            and bool(trec["sets"]["v"]["arms"]["A3_mismap"].get("collapsed_to_a1", False))
        ):
            n_mismap_collapsed_all_sets += 1

        for sn in ("u", "v"):
            n_forced_total += 1
            if bool(trec["sets"][sn].get("a3_mismap_forced", {}).get("forceable", False)):
                n_forced_forceable += 1

        # Target-level continuous delivered-only values (average of u & v iff BOTH sets delivered & valid!)
        for arm in (*FIVE_ARMS, "A4_rigid_cf"):
            du = trec["sets"]["u"]["arms"].get(arm, {})
            dv = trec["sets"]["v"]["arms"].get(arm, {})
            def _both_avg(key: str) -> Optional[float]:
                vu, vv = du.get(key), dv.get(key)
                if vu is None or vv is None:
                    return None
                if not (math.isfinite(float(vu)) and math.isfinite(float(vv))):
                    return None
                return 0.5 * (float(vu) + float(vv))
            dq_by_arm[arm].append(_both_avg("pr_dockq_unrounded"))
            if trec.get("independent_density_claim_allowed", True):
                rscc_by_arm[arm].append(_both_avg("rscc_free_global"))
                rscc_rna_by_arm[arm].append(_both_avg("rscc_free_local_rna"))
            else:
                rscc_by_arm[arm].append(None)
                rscc_rna_by_arm[arm].append(None)

        per_target_out.append({
            "target_id": tid,
            "reference_vs_map_provenance": str(trec.get("reference_vs_map_provenance", "UNKNOWN")),
            "independent_density_claim_allowed": bool(trec.get("independent_density_claim_allowed", True)),
            "J_target": arm_target_j,
            "Y_prim_fixed_slot": arm_target_y,
            "set_jy": arm_set_jy,
            "a1_a3_linked_fallback_both_sets": is_valid_linked,
        })

    # 1. Sole primary confirmatory contrast: A3 vs A1 on Y_prim_fixed_slot!
    primary_a3_vs_a1 = core_mod.adjudicate_primary_sign_test_all_completions(
        pairs_a1_a3, linked_identical_flags=linked_a1_a3, alpha=alpha, min_nonzero_m=min_nonzero_m,
    )
    primary_9cell = build_9cell_table(pairs_a1_a3)

    # 2. Specificity guard (NO naive independent sign p-value across derangement rows!)
    if n_fam == 0:
        spec_status = "UNIDENTIFIED_EMPTY_COHORT"
    elif n_mismap_collapsed_all_sets == n_fam:
        spec_status = "UNIDENTIFIED_A3_MISMAP_COLLAPSED_TO_A1"
    else:
        spec_status = "IDENTIFIABLE_NONCOLLAPSED_MISMAP"

    specificity_guard = {
        "specificity_identifiability": spec_status,
        "n_targets_mismap_collapsed_to_a1_both_sets": n_mismap_collapsed_all_sets,
        "n_targets_total": n_fam,
        "nine_cell_A3_vs_A1": primary_9cell,
        "nine_cell_A3_vs_A3_mismap_NO_INDEPENDENT_SIGN_P": build_9cell_table(pairs_a3_mis),
        "nine_cell_A3_vs_A2": build_9cell_table(pairs_a3_a2),
        "a3_mismap_forced_isolated_diagnostic": {
            "n_forceable_sets": n_forced_forceable,
            "n_total_sets": n_forced_total,
            "disclosed_rule_change_warning": True,
            "note": "Read-only diagnostic; rule-change mixing disclosed; never coerced to A1.",
        },
    }

    # 3. Exploratory necessary escalation condition (A4 vs A3 & A4 vs A2; ties/? NOT positive!)
    a4_vs_a3_y_9cell = build_9cell_table(pairs_a3_a4)
    a4_vs_a2_y_9cell = build_9cell_table(pairs_a2_a4)
    a4_vs_a3_dq = summarize_paired_continuous_delivered_only(dq_by_arm["A3"], dq_by_arm["A4"])
    a4_vs_a3_rscc = summarize_paired_continuous_delivered_only(rscc_by_arm["A3"], rscc_by_arm["A4"])
    a4_vs_a2_dq = summarize_paired_continuous_delivered_only(dq_by_arm["A2"], dq_by_arm["A4"])
    a4_vs_a2_rscc = summarize_paired_continuous_delivered_only(rscc_by_arm["A2"], rscc_by_arm["A4"])

    # Necessary (NOT automatically authorizing!) escalation condition:
    #   - Positive net win & positive median delta on BOTH delivered PR-DockQ AND held-out RSCC_free
    #   - Zero adverse regression on Y_prim_fixed_slot (`10` == 0 and no unknown-regression override!)
    no_adverse_y_reg = (a4_vs_a3_y_9cell["10"] == 0)
    pos_dq = (
        a4_vs_a3_dq["n_paired_valid"] > 0
        and a4_vs_a3_dq["n_b_gt_a"] > a4_vs_a3_dq["n_a_gt_b"]
        and (a4_vs_a3_dq["median_delta_b_minus_a"] or 0.0) > 0.0
    )
    pos_rscc = (
        a4_vs_a3_rscc["n_paired_valid"] > 0
        and a4_vs_a3_rscc["n_b_gt_a"] > a4_vs_a3_rscc["n_a_gt_b"]
        and (a4_vs_a3_rscc["median_delta_b_minus_a"] or 0.0) > 0.0
    )
    nec_met = bool(no_adverse_y_reg and pos_dq and pos_rscc)

    exploratory_escalation = {
        "scope": "STRICTLY_EXPLORATORY_MECHANISTIC_NECESSARY_CONDITION_ONLY_NEVER_AUTO_AUTHORIZES_PF_VJP_SDEDIT",
        "necessary_escalation_condition_met": nec_met,
        "criteria_breakdown": {
            "zero_adverse_Y_prim_fixed_slot_regression_A4_vs_A3": no_adverse_y_reg,
            "positive_delivered_PR_DockQ_A4_gt_A3": pos_dq,
            "positive_heldout_RSCC_free_A4_gt_A3": pos_rscc,
        },
        "A4_vs_A3_Y_prim_9cell": a4_vs_a3_y_9cell,
        "A4_vs_A3_delivered_PR_DockQ": a4_vs_a3_dq,
        "A4_vs_A3_heldout_RSCC_free": a4_vs_a3_rscc,
        "A4_vs_A2_Y_prim_9cell": a4_vs_a2_y_9cell,
        "A4_vs_A2_delivered_PR_DockQ": a4_vs_a2_dq,
        "A4_vs_A2_heldout_RSCC_free": a4_vs_a2_rscc,
    }

    # 4. Counterfactual descriptive algebraic identity: C - B = (C - R) + (R - B)
    counterfactual_identities = {
        "PR_DockQ": compute_counterfactual_additive_identity(
            dq_by_arm["A1"], dq_by_arm["A4_rigid_cf"], dq_by_arm["A4"], metric_name="PR_DockQ"
        ),
        "RSCC_free_global": compute_counterfactual_additive_identity(
            rscc_by_arm["A1"], rscc_by_arm["A4_rigid_cf"], rscc_by_arm["A4"], metric_name="RSCC_free_global"
        ),
    }

    return {
        "schema": "phase6_card7_gate3c_adjudication_v1",
        "n_families": n_fam,
        "sole_primary_confirmatory_A3_vs_A1": {
            "endpoint": "Y_prim_fixed_slot",
            "nine_cell": primary_9cell,
            "sign_test_all_compatible_completions": primary_a3_vs_a1,
        },
        "specificity_guard": specificity_guard,
        "exploratory_escalation_A4_vs_A3_and_A2": exploratory_escalation,
        "counterfactual_algebraic_identities": counterfactual_identities,
        "per_target_summary": per_target_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("eval_locked_once",), required=True)
    ap.add_argument("--confirm_single_shot_unseal", action="store_true")
    args = ap.parse_args()
    if not args.confirm_single_shot_unseal:
        raise Gate3CCard7Error("ERR_MUST_CONFIRM_SINGLE_SHOT_UNSEAL_AND_OBTAIN_CODEX1_SIGN_OFF")
    raise Gate3CCard7Error("ERR_LIVE_GATE3C_BLOCKED_PENDING_GATE3B_BLIND_LOCK_AND_CODEX1_CONVERGED")


if __name__ == "__main__":
    main()
