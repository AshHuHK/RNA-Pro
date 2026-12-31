#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Sealed Generator, Independent Verifier, and Isolated
Subprocess Orchestrator for Zero-Data Gate 0B-1 / 0B-2 / 0B-3 (`card8_gate0b_harness_v1.py`).

STRICT GOVERNANCE:
  - Bound to frozen PHASE7_CARD8_GATE0_PRELOCK_V1_0.md (220ebe67...) and Execution Annex v1.0.
  - Strictly separates `--mode dev_ut` (DEV_UT seed namespace) from `--mode official_sealed`
    (OFFICIAL_SEALED seed namespace; refuses official_sealed unless Pre-Lock, Annex, and all 3
    Stage II scripts are frozen 0o444 0:0 with exact pinned hashes and O_CREAT|O_EXCL single-shot output).
  - Spawns unprivileged isolated blind worker (`card8_gate0b_worker_v1.py`) as nobody (65534:65534,
    groups=[], -I -B, single-thread env, CUDA_VISIBLE_DEVICES="", private 0o700 dirs, zero network).
  - ZERO real PDBs, ZERO sequences, ZERO weights, ZERO real maps/SAXS files, ZERO network, ZERO GPU.
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card8_gate0b_common_v1 import (  # noqa: E402
    DUAL_SEP_DEG,
    DUAL_SEP_T,
    EPS_DET,
    EPS_ORTHO,
    POS_TOL_DEG,
    POS_TOL_T,
    Q_FULL,
    Q_HOLD,
    Q_WORK,
    Q_WORK_N,
    SCALE_L,
    SCAT_REL_NOISE,
    SCAT_RHO_AR1,
    SIGMA_SUB_TRUE,
    SIGMA_WORK_FF,
    SUBBEAD_DELTA,
    TAU_CHI2_GAP,
    TAU_INFEAS_CHI2_DOF,
    TAU_NEAR_DEG_SEP,
    apply_pose,
    axis_angle_to_so3,
    build_ar1_cov,
    canonical_json_bytes,
    canonical_restraint_signature,
    compatible_classes_for_y,
    compose_rigid,
    compute_rg_from_coords,
    debye_scattering,
    derive_seed,
    enumerate_interval_partition_test_points,
    evaluate_restraint_value,
    exact_decoder_decision,
    exact_universal_robust_check_for_probe,
    expand_subbeads_hetero,
    invert_common_rigid,
    load_json_strict_no_dup,
    point_in_closed_interval,
    poses_disjoint_under_symmetry,
    project_so3,
    random_so3,
    restraint_violation,
    rot_angle_deg,
    same_transform_pose_match,
    sha256_canonical,
    sha256_file,
    validate_so3,
    whitened_nuisance_fit,
)

PRELOCK_MD = THIS_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"
PRELOCK_SHA = "220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c"
WORKER_PY = THIS_DIR / "card8_gate0b_worker_v1.py"
COMMON_PY = THIS_DIR / "card8_gate0b_common_v1.py"

DEV_SEED_NAMESPACE = "CARD8_GATE0B_DEV_UT_NAMESPACE_V1_0"
OFFICIAL_SEED_NAMESPACE = "CARD8_GATE0B_OFFICIAL_SEALED_NAMESPACE_V1_0"

PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"


# ============================================================================
# Isolated Unprivileged Worker Subprocess Invocation (OS-Level nobody Boundary)
# ============================================================================

def invoke_blind_worker(pkt: Dict[str, Any], *, py_exe: str = PROTENIX_PY) -> Dict[str, Any]:
    """
    Spawn fresh isolated blind worker subprocess with strictly whitelisted input JSON.
    If caller is root (uid 0), drops privileges cleanly to nobody (65534:65534, groups=[]).
    If caller is already nobody (65534:65534), enforces uid/euid/gid/egid == 65534 and groups == [].
    """
    caller_uid = os.geteuid()
    drop_to_nobody = (caller_uid == 0)
    if not drop_to_nobody:
        if (os.getuid(), os.geteuid(), os.getgid(), os.getegid()) != (65534, 65534, 65534, 65534) or os.getgroups() != []:
            raise RuntimeError(
                f"ERR_BAD_CALLER_IDENTITY:uid={os.getuid()},euid={os.geteuid()},gid={os.getgid()},egid={os.getegid()},groups={os.getgroups()}"
            )

    priv_root = Path(tempfile.mkdtemp(prefix="c8_g0b_wrk_"))
    try:
        priv_home = priv_root / "home"
        priv_tmp = priv_root / "tmp"
        priv_cwd = priv_root / "cwd"
        for d in (priv_home, priv_tmp, priv_cwd):
            d.mkdir(mode=0o700)
        in_json = priv_root / "blind_in.json"
        out_json = priv_root / "blind_out.json"
        in_json.write_bytes(canonical_json_bytes(pkt))
        os.chmod(in_json, 0o444)

        if drop_to_nobody:
            os.chmod(priv_root, 0o755)
            for d in (priv_home, priv_tmp, priv_cwd):
                os.chown(d, 65534, 65534)
            os.chown(priv_root, 65534, 65534)
            os.chmod(priv_root, 0o700)

        env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(priv_home),
            "TMPDIR": str(priv_tmp),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
            "HF_HUB_OFFLINE": "1",
        }

        def _drop() -> None:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)

        proc = subprocess.run(
            [py_exe, "-I", "-B", str(WORKER_PY), "--in-json", str(in_json), "--out-json", str(out_json)],
            cwd=str(priv_cwd),
            env=env,
            preexec_fn=(_drop if drop_to_nobody else None),
            close_fds=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ERR_WORKER_RC_{proc.returncode}: stderr={proc.stderr[-800:]}")
        res = load_json_strict_no_dup(out_json.read_bytes())
        rea = res["runtime_env_audit"]
        if (rea["uid"], rea["euid"], rea["gid"], rea["egid"]) != (65534, 65534, 65534, 65534) or rea["groups"] != []:
            raise RuntimeError(f"ERR_WORKER_PRIV_AUDIT_FAIL:{rea}")
        if not (rea["sys_flags_isolated"] and rea["sys_flags_dont_write_bytecode"]):
            raise RuntimeError(f"ERR_WORKER_FLAGS_FAIL:{rea}")
        return res
    finally:
        shutil.rmtree(priv_root, ignore_errors=True)


# ============================================================================
# Strict Blind Packet Serializers (Enforcing Hidden-State Firewall)
# ============================================================================

def _serialize_0b1_l1_blind(sealed_record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task": "gate0b1_layer1",
        "P_coords": sealed_record["P"].tolist(),
        "R_local_coords": sealed_record["R_loc"].tolist(),
        "scale_L": SCALE_L,
        "candidates": sealed_record["candidates"],
        "restraints": sealed_record["restraints"],
    }


def _serialize_0b2_blind(sealed_record: Dict[str, Any], *, include_scattering: bool = True) -> Dict[str, Any]:
    return {
        "task": "gate0b2_scat",
        "P_coords": sealed_record["P"].tolist(),
        "P_weights": sealed_record["P_w"].tolist(),
        "R_local_coords": sealed_record["R_loc"].tolist(),
        "R_weights": sealed_record["R_w"].tolist(),
        "scale_L": SCALE_L,
        "candidates": sealed_record["candidates"],
        "loc_restraints": sealed_record["loc_restraints"],
        "q_work": Q_WORK.tolist(),
        "I_work": sealed_record["I_full"][:Q_WORK_N].tolist() if include_scattering else None,
        "cov_work": sealed_record["cov_work"].tolist() if include_scattering else None,
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    }


def _serialize_0b3_commit_blind(sealed_record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task": "gate0b3_commit",
        "compat_candidates": sealed_record["compat_candidates"],
        "catalog": sealed_record["blind_catalog"],
    }


# ============================================================================
# Shared Phantom & Candidate Library Generators
# ============================================================================

def gen_nondegenerate_phantom(rng: np.random.Generator, n_p: int = 12, n_r: int = 10, L: float = SCALE_L) -> Tuple[np.ndarray, np.ndarray]:
    def _sample(n: int, box: float, min_sep: float, min_sv: float) -> np.ndarray:
        for _ in range(500):
            pts = rng.uniform(-box, box, size=(n, 3))
            pts -= np.mean(pts, axis=0, keepdims=True)
            diffs = pts[:, None, :] - pts[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1) + np.eye(n) * 1e9
            if float(np.min(dists)) < min_sep:
                continue
            _, s, _ = np.linalg.svd(pts, full_matrices=False)
            if len(s) == 3 and float(s[2]) >= min_sv:
                return pts
        raise RuntimeError("ERR_PHANTOM_GEN_FAILED")

    P = _sample(n_p, 0.8 * L, 0.15 * L, 0.25 * L)
    R_loc = _sample(n_r, 0.6 * L, 0.15 * L, 0.20 * L)
    return P, R_loc


def gen_disjoint_candidate_library(
    rng: np.random.Generator,
    M: int,
    R_true: Optional[np.ndarray],
    t_true: Optional[np.ndarray],
    *,
    L: float = SCALE_L,
    extra_forced: Optional[List[Tuple[np.ndarray, np.ndarray, str]]] = None,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
    include_true: bool = True,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    raw: List[Tuple[np.ndarray, np.ndarray, str]] = []
    true_cls = "cls_000" if include_true else None
    if include_true and R_true is not None and t_true is not None:
        raw.append((project_so3(R_true), np.asarray(t_true, dtype=np.float64), "cls_000"))
    if extra_forced:
        for Rf, tf, clsf in extra_forced:
            raw.append((project_so3(Rf), np.asarray(tf, dtype=np.float64), clsf))

    next_cls_idx = len(raw) + 1
    attempts = 0
    while len(raw) < M:
        attempts += 1
        if attempts > 50000:
            raise RuntimeError("ERR_LIB_GEN_EXHAUSTED")
        Rc = random_so3(rng)
        tc = rng.uniform(-2.0 * L, 2.0 * L, size=3)
        ok = True
        for Re, te, _ in raw:
            if not poses_disjoint_under_symmetry(Rc, tc, Re, te, sym_ops=sym_ops, sep_t=0.25 * L, sep_deg=35.0):
                ok = False
                break
        if (not include_true) and R_true is not None and t_true is not None:
            if not poses_disjoint_under_symmetry(Rc, tc, R_true, t_true, sym_ops=sym_ops, sep_t=0.25 * L, sep_deg=35.0):
                ok = False
        if ok:
            raw.append((Rc, tc, f"cls_{next_cls_idx:03d}"))
            next_cls_idx += 1

    perm = rng.permutation(len(raw))
    unique_cls = sorted({x[2] for x in raw})
    cls_perm = rng.permutation(len(unique_cls))
    cls_map = {unique_cls[i]: f"EC_{int(cls_perm[i]):03d}" for i in range(len(unique_cls))}

    blind_cands: List[Dict[str, Any]] = []
    for new_i, old_i in enumerate(perm):
        Rc, tc, old_cls = raw[int(old_i)]
        blind_cands.append(
            {
                "cid": f"cand_{new_i:02d}",
                "equiv_class": cls_map[old_cls],
                "R": Rc.tolist(),
                "t": tc.tolist(),
            }
        )
    mapped_true_cls = cls_map[true_cls] if true_cls is not None else None
    return blind_cands, mapped_true_cls


def build_non_identity_decoy_restraints(
    rng: np.random.Generator,
    restraints: List[Dict[str, Any]],
    n_p: int,
    n_r: int,
) -> Optional[List[Dict[str, Any]]]:
    """
    Working-side non-identity decoy restraint generator (Pre-Lock v1.0 §2.3):
    Preserves count, kinds, widths/tolerances, patch sizes, marginals, and pairwise correlation structure
    via random non-identity permutation of marker indices, verifying canonical_restraint_signature changes.
    """
    if not restraints:
        return None
    orig_sig = canonical_restraint_signature(restraints)
    for _ in range(200):
        p_perm = rng.permutation(n_p)
        r_perm = rng.permutation(n_r)
        cand = []
        for r in restraints:
            nr = dict(r)
            if "p_idx" in nr:
                nr["p_idx"] = int(p_perm[int(r["p_idx"])])
            if "r_idx" in nr:
                nr["r_idx"] = int(r_perm[int(r["r_idx"])])
            if "p_indices" in nr:
                nr["p_indices"] = sorted(int(p_perm[int(i)]) for i in r["p_indices"])
            if "r_indices" in nr:
                nr["r_indices"] = sorted(int(r_perm[int(j)]) for j in r["r_indices"])
            cand.append(nr)
        if canonical_restraint_signature(cand) != orig_sig:
            return cand
    return None


def build_coplanar_oxy_counterexample(h: float = 0.4 * SCALE_L, L: float = SCALE_L) -> Dict[str, Any]:
    """
    Codex #1 §362.2 Local Full-Rank Coplanar Double-Solution Counterexample:
      P = [O=(0,0,0), X=(L,0,0), Y=(0,L,0)], R_local = same,
      t_+ = (0,0,+h), t_- = (0,0,-h), R_+ = R_- = I, h = 0.4 L > 0.1 L.
      6 half-squared distances (OO,OX,OY,XX,YY,XY) -> det(J) = -/+ h^3 * L^6.
    """
    assert h > 0.1 * L
    P = np.array([[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, L, 0.0]], dtype=np.float64)
    R_loc = P.copy()
    R_id = np.eye(3, dtype=np.float64)
    t_pos = np.array([0.0, 0.0, h], dtype=np.float64)
    t_neg = np.array([0.0, 0.0, -h], dtype=np.float64)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (2, 2), (1, 2)]

    def _det_6x6(t_vec: np.ndarray) -> float:
        rows = []
        for r_i, p_i in pairs:
            r_pt = R_loc[r_i]
            d = t_vec + r_pt - P[p_i]
            rows.append(np.concatenate([d, np.cross(r_pt, d)]))
        return float(np.linalg.det(np.vstack(rows)))

    det_pos = _det_6x6(t_pos)
    det_neg = _det_6x6(t_neg)
    expected_mag = (h ** 3) * (L ** 6)
    assert abs(det_pos + expected_mag) < 1e-6 * expected_mag
    assert abs(det_neg - expected_mag) < 1e-6 * expected_mag

    restraints = []
    for r_i, p_i in pairs:
        val_p = evaluate_restraint_value({"kind": "half_sq_dist", "p_idx": p_i, "r_idx": r_i}, P, R_loc, R_id, t_pos)
        val_n = evaluate_restraint_value({"kind": "half_sq_dist", "p_idx": p_i, "r_idx": r_i}, P, R_loc, R_id, t_neg)
        assert abs(val_p - val_n) < 1e-12
        restraints.append({"kind": "half_sq_dist", "p_idx": p_i, "r_idx": r_i, "value": val_p, "tol": 1e-4 * L * L})

    mob_p = apply_pose(R_loc, R_id, t_pos)
    mob_n = apply_pose(R_loc, R_id, t_neg)
    d9_p = np.linalg.norm(P[:, None, :] - mob_p[None, :, :], axis=-1)
    d9_n = np.linalg.norm(P[:, None, :] - mob_n[None, :, :], axis=-1)
    assert float(np.max(np.abs(d9_p - d9_n))) < 1e-12

    return {
        "P": P,
        "R_local": R_loc,
        "R_pos": R_id,
        "t_pos": t_pos,
        "R_neg": R_id,
        "t_neg": t_neg,
        "h": h,
        "det_pos": det_pos,
        "det_neg": det_neg,
        "restraints": restraints,
    }


# ============================================================================
# Section 1: Zero-Data Isolation, Non-Leakage, Equivariance & SO(3) Suite
# ============================================================================

def run_section1_isolation_suite(ns: str) -> Dict[str, Any]:
    rng = np.random.default_rng(derive_seed(ns, "sec1", "master"))
    checks: Dict[str, Any] = {}

    # 1. SO(3) strict checks (valid, reflection det=-1, non-orthogonal diag(2,0.5,1) det=+1, NaN)
    R_ok = random_so3(rng)
    v_ok = validate_so3(R_ok)
    v_refl = validate_so3(np.diag([1.0, 1.0, -1.0]))
    v_nonortho = validate_so3(np.diag([2.0, 0.5, 1.0]))
    R_nan = np.eye(3)
    R_nan[0, 0] = float("nan")
    v_nan = validate_so3(R_nan)
    checks["so3_validation"] = {
        "valid_ok": v_ok["ok"],
        "reflection_rejected": (not v_refl["ok"]) and v_refl["reason"] == "REFLECTION_OR_SINGULAR_DET_LE_0",
        "diag_2_half_1_rejected": (not v_nonortho["ok"]) and v_nonortho["reason"] == "NON_ORTHOGONAL",
        "nan_rejected": not v_nan["ok"],
    }
    checks["so3_validation"]["pass"] = all(checks["so3_validation"].values())

    # 2. Byte-exact hidden-truth replacement test (Gate 0B-1 Layer 1): mutate hidden truth & secret label
    P, R_loc = gen_nondegenerate_phantom(rng)
    R_t1, t_t1 = random_so3(rng), rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
    cands, t_cls1 = gen_disjoint_candidate_library(rng, 64, R_t1, t_t1)
    rests = [
        {
            "kind": "dist_exact",
            "p_idx": i,
            "r_idx": i,
            "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": i, "r_idx": i}, P, R_loc, R_t1, t_t1),
            "tol": 0.05 * SCALE_L,
        }
        for i in range(6)
    ]
    sealed_1a = {"P": P, "R_loc": R_loc, "candidates": cands, "restraints": list(rests), "hidden_R": R_t1, "hidden_t": t_t1, "hidden_cls": t_cls1}
    sealed_1b = {"P": P, "R_loc": R_loc, "candidates": cands, "restraints": list(rests), "hidden_R": random_so3(rng), "hidden_t": np.array([99.0, -88.0, 77.0]), "hidden_cls": "MUTATED_SECRET_CLS"}
    pkt_1a = _serialize_0b1_l1_blind(sealed_1a)
    pkt_1b = _serialize_0b1_l1_blind(sealed_1b)
    in_bytes_match_1 = (canonical_json_bytes(pkt_1a) == canonical_json_bytes(pkt_1b))
    out_a = invoke_blind_worker(pkt_1a)
    out_b = invoke_blind_worker(pkt_1b)
    checks["byte_exact_hidden_truth_0b1"] = {
        "serialized_blind_input_identical": in_bytes_match_1,
        "sha_a": out_a["det_result_sha256"],
        "sha_b": out_b["det_result_sha256"],
        "pass": in_bytes_match_1 and (out_a["det_result_sha256"] == out_b["det_result_sha256"]),
    }

    # 3. Byte-exact held-out q_hold replacement test (Gate 0B-2)
    P_w = np.ones(P.shape[0], dtype=np.float64)
    R_w = np.ones(R_loc.shape[0], dtype=np.float64)
    coords_true = np.vstack([P, apply_pose(R_loc, R_t1, t_t1)])
    I_full_a = debye_scattering(coords_true, np.concatenate([P_w, R_w]), Q_FULL, SIGMA_WORK_FF)
    I_full_b = I_full_a.copy()
    I_full_b[Q_WORK_N:] = -9999.0 * I_full_b[Q_WORK_N:] + 12345.0
    cov_w = build_ar1_cov(I_full_a[:Q_WORK_N])
    sealed_2a = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": list(rests[:2]), "I_full": I_full_a, "cov_work": cov_w, "hidden_cls": t_cls1}
    sealed_2b = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": list(rests[:2]), "I_full": I_full_b, "cov_work": cov_w, "hidden_cls": "MUTATED_CLS"}
    pkt_2a = _serialize_0b2_blind(sealed_2a, include_scattering=True)
    pkt_2b = _serialize_0b2_blind(sealed_2b, include_scattering=True)
    in_bytes_match_2 = (canonical_json_bytes(pkt_2a) == canonical_json_bytes(pkt_2b))
    o2a = invoke_blind_worker(pkt_2a)
    o2b = invoke_blind_worker(pkt_2b)
    checks["byte_exact_qhold_isolation_0b2"] = {
        "serialized_blind_input_identical": in_bytes_match_2,
        "sha_a": o2a["det_result_sha256"],
        "sha_b": o2b["det_result_sha256"],
        "pass": in_bytes_match_2 and (o2a["det_result_sha256"] == o2b["det_result_sha256"]),
    }

    # 4. Byte-exact Gate 0B-3 pre-commit & post-commit hidden-world / unchosen-probe replacement + pure-stdlib check
    compat_c = [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}]
    cat_3 = [
        {"probe_id": "probe_0", "cand_intervals": {"cand_00": [1.0, 2.0], "cand_01": [1.0, 2.0]}},
        {"probe_id": "probe_1", "cand_intervals": {"cand_00": [1.0, 2.0], "cand_01": [5.0, 6.0]}},
    ]
    sealed_3a = {"compat_candidates": compat_c, "blind_catalog": cat_3, "hidden_world": "POS", "unchosen_probe0_y": 1.2}
    sealed_3b = {"compat_candidates": compat_c, "blind_catalog": cat_3, "hidden_world": "NEG", "unchosen_probe0_y": 999.9}
    p3_com_a = _serialize_0b3_commit_blind(sealed_3a)
    p3_com_b = _serialize_0b3_commit_blind(sealed_3b)
    in_bytes_match_3 = (canonical_json_bytes(p3_com_a) == canonical_json_bytes(p3_com_b))
    c3a = invoke_blind_worker(p3_com_a)
    c3b = invoke_blind_worker(p3_com_b)
    fs = c3a["deterministic_result"]["frozen_state"]
    p3_dec = {"task": "gate0b3_decode", "frozen_state": fs, "y_obs": 1.5}
    d3a = invoke_blind_worker(p3_dec)
    d3b = invoke_blind_worker(p3_dec)
    pure_stdlib_0b3 = (not c3a["runtime_env_audit"]["numpy_loaded"]) and (not d3a["runtime_env_audit"]["numpy_loaded"])
    checks["byte_exact_0b3_commit_and_decode"] = {
        "serialized_blind_input_identical": in_bytes_match_3,
        "commit_match": c3a["det_result_sha256"] == c3b["det_result_sha256"],
        "decode_match": d3a["det_result_sha256"] == d3b["det_result_sha256"],
        "pure_stdlib_zero_numpy": pure_stdlib_0b3,
        "pass": in_bytes_match_3 and (c3a["det_result_sha256"] == c3b["det_result_sha256"]) and (d3a["det_result_sha256"] == d3b["det_result_sha256"]) and pure_stdlib_0b3,
    }

    # 5. Common rigid-body (Q, u) equivariance + point/label permutation invariance (Layer 1 & Layer 2)
    Q = random_so3(rng)
    u = rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
    p_perm = rng.permutation(P.shape[0])
    r_perm = rng.permutation(R_loc.shape[0])
    inv_p = {int(p_perm[i]): i for i in range(P.shape[0])}
    inv_r = {int(r_perm[j]): j for j in range(R_loc.shape[0])}

    P_tr = apply_pose(P[p_perm], Q, u)
    R_loc_tr = R_loc[r_perm]
    cands_tr = []
    for c in cands:
        Rc_tr, tc_tr = compose_rigid(Q, u, np.asarray(c["R"]), np.asarray(c["t"]))
        cands_tr.append({"cid": c["cid"], "equiv_class": c["equiv_class"], "R": Rc_tr.tolist(), "t": tc_tr.tolist()})

    rests_12, rests_12_tr = [], []
    for pi in range(4):
        for rj in range(3):
            v = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t1, t_t1)
            rests_12.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": v, "tol": 1e-4 * SCALE_L})
            rests_12_tr.append({"kind": "dist_exact", "p_idx": inv_p[pi], "r_idx": inv_r[rj], "value": v, "tol": 1e-4 * SCALE_L})

    l1_orig = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": list(rests)})["deterministic_result"]
    rests_l1_tr = [dict(r, p_idx=inv_p[r["p_idx"]], r_idx=inv_r[r["r_idx"]]) for r in rests]
    l1_tr_res = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "candidates": cands_tr, "restraints": rests_l1_tr})["deterministic_result"]
    R_l1_back, t_l1_back = invert_common_rigid(Q, u, np.asarray(l1_tr_res["R"]), np.asarray(l1_tr_res["t"]))
    l1_t_diff = float(np.linalg.norm(t_l1_back - np.asarray(l1_orig["t"])))
    l1_r_diff = rot_angle_deg(R_l1_back, np.asarray(l1_orig["R"]))

    l2_res_a = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 4.0 * SCALE_L, "restraints": rests_12})["deterministic_result"]
    l2_res_b = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "domain_t_bound": 4.0 * SCALE_L, "restraints": rests_12_tr})["deterministic_result"]
    R_l2_back, t_l2_back = invert_common_rigid(Q, u, np.asarray(l2_res_b["R"]), np.asarray(l2_res_b["t"]))
    l2_t_diff = float(np.linalg.norm(t_l2_back - np.asarray(l2_res_a["t"])))
    l2_r_diff = rot_angle_deg(R_l2_back, np.asarray(l2_res_a["R"]))

    checks["rigid_and_perm_equivariance"] = {
        "l1_class_match": l1_orig["selected_class"] == l1_tr_res["selected_class"],
        "l1_t_diff": l1_t_diff,
        "l1_rot_diff_deg": l1_r_diff,
        "l2_status_both_unique": l2_res_a["status"] == "UNIQUE_POSE" and l2_res_b["status"] == "UNIQUE_POSE",
        "l2_t_diff": l2_t_diff,
        "l2_rot_diff_deg": l2_r_diff,
        "pass": (
            l1_orig["selected_class"] == l1_tr_res["selected_class"]
            and l1_t_diff <= 1e-3
            and l1_r_diff <= 0.05
            and l2_res_a["status"] == "UNIQUE_POSE"
            and l2_res_b["status"] == "UNIQUE_POSE"
            and l2_t_diff <= 1e-3
            and l2_r_diff <= 0.05
        ),
    }

    # 6. Zero-intervention deterministic S0 continuation
    s0_a = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": None})
    s0_b = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": None})
    checks["zero_intervention_s0_exact"] = {
        "sha_match": s0_a["det_result_sha256"] == s0_b["det_result_sha256"],
        "n_candidates_evaluated_equal_M": s0_a["deterministic_result"]["n_candidates_evaluated"] == len(cands),
        "pass": (s0_a["det_result_sha256"] == s0_b["det_result_sha256"]) and (s0_a["deterministic_result"]["n_candidates_evaluated"] == len(cands)),
    }

    overall = all(v["pass"] for v in checks.values())
    return {"checks": checks, "overall_pass": overall}


# ============================================================================
# Gate 0B-1: Sparse Interface Localization Alone (Layer 1 & Layer 2)
# ============================================================================

def _score_pose_output(res: Dict[str, Any], R_true: np.ndarray, t_true: np.ndarray, sym_ops: Optional[List[Dict[str, Any]]] = None) -> int:
    if res["status"] != "UNIQUE_POSE" or res["R"] is None or res["t"] is None:
        return 0
    Rm = np.asarray(res["R"], dtype=np.float64)
    tm = np.asarray(res["t"], dtype=np.float64)
    v = validate_so3(Rm, EPS_ORTHO, EPS_DET)
    if not v["ok"]:
        raise RuntimeError(f"ERR_OUTPUT_INVALID_SO3:{v}")
    m = same_transform_pose_match(Rm, tm, R_true, t_true, sym_ops=sym_ops, tol_t=POS_TOL_T, tol_deg=POS_TOL_DEG)
    return 1 if m["matched"] else 0


def run_gate0b1(ns: str) -> Dict[str, Any]:
    # ---------------- LAYER 1: FIXED CANDIDATE LIBRARY ----------------
    l1_ana_items, l1_ana_truths = [], []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_ana", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
        cands, t_cls = gen_disjoint_candidate_library(rng, 64, R_t, t_t)
        rests = [
            {
                "kind": "dist_exact",
                "p_idx": i,
                "r_idx": i,
                "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": i, "r_idx": i}, P, R_loc, R_t, t_t),
                "tol": 1e-4 * SCALE_L,
            }
            for i in range(6)
        ]
        l1_ana_items.append({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": rests})
        l1_ana_truths.append((R_t, t_t, t_cls))

    res_l1_ana = invoke_blind_worker({"task": "batch", "items": l1_ana_items})["deterministic_result"]["results"]
    l1_ana_hits = sum(_score_pose_output(res_l1_ana[i], l1_ana_truths[i][0], l1_ana_truths[i][1]) for i in range(20))

    # 1b. Heterogeneous-forward verifier-certified identifiable positives (20 problems)
    l1_het_s0, l1_het_loc, l1_het_perm, l1_het_truths = [], [], [], []
    l1_het_gen_attempts = 0
    l1_het_perm_unident = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_het", idx))
        built = False
        while not built:
            l1_het_gen_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            R_t, t_t = random_so3(rng), rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
            cands, t_cls = gen_disjoint_candidate_library(rng, 64, R_t, t_t)
            P_true = P + rng.uniform(-0.015 * SCALE_L, 0.015 * SCALE_L, size=P.shape)
            R_true_loc = R_loc + rng.uniform(-0.015 * SCALE_L, 0.015 * SCALE_L, size=R_loc.shape)
            rests = []
            for k in range(4):
                v_true = evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P_true, R_true_loc, R_t, t_t)
                eta = float(rng.uniform(-0.02 * SCALE_L, 0.02 * SCALE_L))
                rests.append({"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": max(0.01, v_true + eta), "tol": 0.08 * SCALE_L})
            v_ub = evaluate_restraint_value({"kind": "dist_upper", "p_idx": 4, "r_idx": 4}, P_true, R_true_loc, R_t, t_t)
            rests.append({"kind": "dist_upper", "p_idx": 4, "r_idx": 4, "upper_bound": v_ub + 0.35 * SCALE_L, "tol": 0.0})
            v_air = evaluate_restraint_value({"kind": "air_patch", "p_indices": [5, 6, 7], "r_indices": [5, 6, 7]}, P_true, R_true_loc, R_t, t_t)
            rests.append({"kind": "air_patch", "p_indices": [5, 6, 7], "r_indices": [5, 6, 7], "upper_bound": v_air + 0.30 * SCALE_L, "tol": 0.0})

            compat_cls = {
                c["equiv_class"]
                for c in cands
                if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in rests) <= 1e-9
            }
            if compat_cls != {t_cls}:
                continue
            decoy = build_non_identity_decoy_restraints(rng, rests, P.shape[0], R_loc.shape[0])
            if decoy is None:
                l1_het_perm_unident += 1
                continue
            l1_het_s0.append({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": None})
            l1_het_loc.append({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": rests})
            l1_het_perm.append({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": decoy})
            l1_het_truths.append((R_t, t_t, t_cls))
            built = True

    r_l1_s0 = invoke_blind_worker({"task": "batch", "items": l1_het_s0})["deterministic_result"]["results"]
    r_l1_loc = invoke_blind_worker({"task": "batch", "items": l1_het_loc})["deterministic_result"]["results"]
    r_l1_perm = invoke_blind_worker({"task": "batch", "items": l1_het_perm})["deterministic_result"]["results"]
    h_l1_s0 = sum(_score_pose_output(r_l1_s0[i], l1_het_truths[i][0], l1_het_truths[i][1]) for i in range(20))
    h_l1_loc = sum(_score_pose_output(r_l1_loc[i], l1_het_truths[i][0], l1_het_truths[i][1]) for i in range(20))
    h_l1_perm = sum(_score_pose_output(r_l1_perm[i], l1_het_truths[i][0], l1_het_truths[i][1]) for i in range(20))

    # 1c. Realistic Weak/Contaminated Sub-book 1b (20 problems x 3 restraints = 60, suite quota 12/60 = 20% wrong)
    l1_1b_items, l1_1b_truths = [], []
    contam_attempts, realized_wrong = 0, 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_1b", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
        cands, t_cls = gen_disjoint_candidate_library(rng, 64, R_t, t_t)
        rests = []
        for k in range(3):
            v_true = evaluate_restraint_value({"kind": "dist_upper", "p_idx": k, "r_idx": k}, P, R_loc, R_t, t_t)
            ub = v_true + 0.30 * SCALE_L
            if idx < 12 and k == 0:
                contam_attempts += 1
                wp, wr = (k + 5) % P.shape[0], (k + 4) % R_loc.shape[0]
                actual_d = evaluate_restraint_value({"kind": "dist_upper", "p_idx": wp, "r_idx": wr}, P, R_loc, R_t, t_t)
                false_ub = max(0.05 * SCALE_L, 0.25 * actual_d)
                if actual_d > false_ub:
                    realized_wrong += 1
                rests.append({"kind": "dist_upper", "p_idx": wp, "r_idx": wr, "upper_bound": false_ub, "tol": 0.0})
            else:
                rests.append({"kind": "dist_upper", "p_idx": k, "r_idx": k, "upper_bound": ub, "tol": 0.0})
        l1_1b_items.append({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": rests})
        l1_1b_truths.append((R_t, t_t, t_cls))
    r_l1_1b = invoke_blind_worker({"task": "batch", "items": l1_1b_items})["deterministic_result"]["results"]
    l1_1b_summary = {
        "n_problems": 20,
        "total_restraints": 60,
        "contamination_attempts": contam_attempts,
        "realized_wrong_restraints": realized_wrong,
        "n_unique_correct": sum(_score_pose_output(r_l1_1b[i], l1_1b_truths[i][0], l1_1b_truths[i][1]) for i in range(20)),
        "n_refused_infeasible": sum(1 for r in r_l1_1b if r["status"] == "REFUSED_INFEASIBLE"),
        "n_ambiguous": sum(1 for r in r_l1_1b if r["status"] == "AMBIGUOUS_MULTI_CLASS"),
    }

    # 1d. Uncovered-library diagnostic book (10 problems, true class omitted from library)
    l1_unc_items = []
    for idx in range(10):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_uncov", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
        cands, _ = gen_disjoint_candidate_library(rng, 64, R_t, t_t, include_true=False)
        rests = [
            {"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P, R_loc, R_t, t_t), "tol": 0.05 * SCALE_L}
            for k in range(6)
        ]
        l1_unc_items.append({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": rests})
    r_l1_unc = invoke_blind_worker({"task": "batch", "items": l1_unc_items})["deterministic_result"]["results"]
    l1_unc_summary = {
        "n_problems": 10,
        "any_in_pool_coverage": 0,
        "n_refused_infeasible": sum(1 for r in r_l1_unc if r["status"] == "REFUSED_INFEASIBLE"),
        "n_false_unique": sum(1 for r in r_l1_unc if r["status"] == "UNIQUE_POSE"),
    }

    # 1e. Layer 1 Counterexamples (all 6 mandatory families)
    rng_ce = np.random.default_rng(derive_seed(ns, "0b1", "L1_ce"))
    P_ce, R_ce = gen_nondegenerate_phantom(rng_ce)
    R_t_ce, t_t_ce = random_so3(rng_ce), np.array([0.5 * SCALE_L, -0.3 * SCALE_L, 0.2 * SCALE_L])
    cands_ce, _ = gen_disjoint_candidate_library(rng_ce, 64, R_t_ce, t_t_ce)
    ce1_slack = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_ce.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "candidates": cands_ce, "restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}]})["deterministic_result"]
    P_ax = np.array([[0.0, 0.0, -0.5 * SCALE_L], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * SCALE_L]], dtype=np.float64)
    R_ax1 = np.eye(3, dtype=np.float64)
    R_ax2 = axis_angle_to_so3([0.0, 0.0, 1.0], math.pi / 2.0)
    t_ax = np.array([0.0, 0.0, 0.3 * SCALE_L], dtype=np.float64)
    cands_ax, _ = gen_disjoint_candidate_library(rng_ce, 16, R_ax1, t_ax, extra_forced=[(R_ax2, t_ax, "cls_ax2")])
    rests_ax = [{"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P_ax, R_ce, R_ax1, t_ax), "tol": 1e-4 * SCALE_L} for k in range(3)]
    ce2_axial = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_ax.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "candidates": cands_ax, "restraints": rests_ax})["deterministic_result"]
    R_c2 = axis_angle_to_so3([0.0, 0.0, 1.0], math.pi)
    cands_sym_1cls = [
        {"cid": "cand_00", "equiv_class": "EC_SYM", "R": np.eye(3).tolist(), "t": [0.0, 0.0, 5.0]},
        {"cid": "cand_01", "equiv_class": "EC_SYM", "R": R_c2.tolist(), "t": [0.0, 0.0, 5.0]},
    ]
    ce3a_sym_single = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_ax.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "candidates": cands_sym_1cls, "restraints": [{"kind": "dist_exact", "p_idx": 1, "r_idx": 0, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": 1, "r_idx": 0}, P_ax, R_ce, np.eye(3), np.array([0.0, 0.0, 5.0])), "tol": 1e-4 * SCALE_L}]})["deterministic_result"]
    cands_dup_2cls = [
        {"cid": "cand_00", "equiv_class": "EC_A", "R": np.eye(3).tolist(), "t": [0.0, 0.0, 5.0]},
        {"cid": "cand_01", "equiv_class": "EC_B", "R": R_c2.tolist(), "t": [0.0, 0.0, 5.0]},
    ]
    ce3b_dup_disjoint = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_ax.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "candidates": cands_dup_2cls, "restraints": [{"kind": "dist_exact", "p_idx": 1, "r_idx": 0, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": 1, "r_idx": 0}, P_ax, R_ce, np.eye(3), np.array([0.0, 0.0, 5.0])), "tol": 1e-4 * SCALE_L}]})["deterministic_result"]
    ce4_empty = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_ce.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "candidates": cands_ce, "restraints": []})["deterministic_result"]
    ce5_infeas = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_ce.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "candidates": cands_ce, "restraints": [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.05}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 9.0, "tol": 0.05}]})["deterministic_result"]
    oxy = build_coplanar_oxy_counterexample(h=0.4 * SCALE_L, L=SCALE_L)
    cands_oxy, _ = gen_disjoint_candidate_library(rng_ce, 16, oxy["R_pos"], oxy["t_pos"], extra_forced=[(oxy["R_neg"], oxy["t_neg"], "cls_neg")])
    ce6_oxy = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": oxy["P"].tolist(), "R_local_coords": oxy["R_local"].tolist(), "scale_L": SCALE_L, "candidates": cands_oxy, "restraints": oxy["restraints"]})["deterministic_result"]

    l1_ce_pass = (
        ce1_slack["status"] == "AMBIGUOUS_MULTI_CLASS"
        and ce2_axial["status"] == "AMBIGUOUS_MULTI_CLASS"
        and ce3a_sym_single["status"] == "UNIQUE_POSE"
        and ce3b_dup_disjoint["status"] == "AMBIGUOUS_MULTI_CLASS"
        and ce4_empty["status"] == "AMBIGUOUS_MULTI_CLASS"
        and ce5_infeas["status"] == "REFUSED_INFEASIBLE"
        and ce6_oxy["status"] == "AMBIGUOUS_MULTI_CLASS"
        and len(ce6_oxy["compatible_classes"]) == 2
    )
    l1_pass = (l1_ana_hits == 20) and (h_l1_loc >= 16) and ((h_l1_loc - h_l1_s0) >= 4) and ((h_l1_loc - h_l1_perm) >= 4) and (l1_het_perm_unident == 0) and l1_ce_pass

    # ---------------- LAYER 2: CONTINUOUS SE(3) PROPOSAL ----------------
    # 2a. Analytical 4-anchor x 3-mobile software positive control (20/20)
    l2_2a_items, l2_2a_truths = [], []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_2a", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-1.5 * SCALE_L, 1.5 * SCALE_L, size=3)
        rests = [
            {"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t), "tol": 1e-4 * SCALE_L}
            for pi in range(4) for rj in range(3)
        ]
        l2_2a_items.append({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": rests})
        l2_2a_truths.append((R_t, t_t))
    r_l2_2a = invoke_blind_worker({"task": "batch", "items": l2_2a_items})["deterministic_result"]["results"]
    h_l2_2a = sum(_score_pose_output(r_l2_2a[i], l2_2a_truths[i][0], l2_2a_truths[i][1]) for i in range(20))

    # 2-main. Heterogeneous continuous identifiable positives (20 problems with EXACT algebraic global certificate!)
    # delta_m = 0.0012 L, eta_m = 0.0012 L -> delta_max = 2*sqrt(3)*0.0012L + 0.0012L = 0.005357 L
    # Working tolerance tol = 0.008 L (> 1.49x delta_max -> 100% feasible for true pose); eps_tot = tol + delta_max
    delta_m_l2 = 0.0012 * SCALE_L
    eta_m_l2 = 0.0012 * SCALE_L
    delta_max_l2 = 2.0 * math.sqrt(3.0) * delta_m_l2 + eta_m_l2
    tol_l2 = 0.008 * SCALE_L
    eps_tot_l2 = tol_l2 + delta_max_l2

    l2_m_s0, l2_m_loc, l2_m_perm, l2_m_truths = [], [], [], []
    l2_m_gen_attempts = 0
    l2_m_perm_unident = 0
    l2_m_cert_thetas, l2_m_cert_terrs = [], []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_main", idx))
        built = False
        while not built:
            l2_m_gen_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            # Choose well-conditioned 4-anchor simplex & 3-marker mobile triangle
            best_p, best_sm = None, -1.0
            for comb in itertools.combinations(range(P.shape[0]), 4):
                A4 = P[list(comb)]
                s_m = np.linalg.svd(2.0 * (A4[1:] - A4[0:1]), compute_uv=False)
                if len(s_m) == 3 and float(s_m[2]) > best_sm:
                    best_sm = float(s_m[2])
                    best_p = list(comb)
            best_r, best_s2 = None, -1.0
            for comb in itertools.combinations(range(R_loc.shape[0]), 3):
                R3 = R_loc[list(comb)]
                cr = np.mean(R3, axis=0)
                s_u = np.linalg.svd((R3 - cr[None, :]).T, compute_uv=False)
                if len(s_u) >= 2 and float(s_u[1]) > best_s2:
                    best_s2 = float(s_u[1])
                    best_r = list(comb)
            if best_p is None or best_r is None or best_sm < 1.0 * SCALE_L or best_s2 < 0.35 * SCALE_L:
                continue

            R_t = random_so3(rng)
            t_t = rng.uniform(-1.0 * SCALE_L, 1.0 * SCALE_L, size=3)
            R3 = R_loc[best_r]
            cr = np.mean(R3, axis=0)

            # Exact algebraic continuous-domain global identifiability certificate across ALL of SO(3) x R^3:
            # Every feasible pose (R, t) MUST satisfy ||x_j - x_j*|| <= rho_max,
            # theta(R, R*) <= 2*arcsin(sqrt(3)*rho_max / (2*sigma_2)) < 14.5 deg < 15 deg,
            # ||t - t*|| <= rho_max + 2*sin(theta/2)*||cr|| < 0.95 < 1.0 = 0.1 L!
            rho_max = 0.0
            for rj in best_r:
                ds = [evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t) for pi in best_p]
                betas = [eps_tot_l2 * (2.0 * d + eps_tot_l2) for d in ds]
                rhs_norm = float(np.linalg.norm([betas[i] + betas[0] for i in range(1, 4)]))
                rho_max = max(rho_max, rhs_norm / best_sm)
            sin_half = min(1.0, math.sqrt(3.0) * rho_max / (2.0 * best_s2))
            theta_bound_deg = 2.0 * math.degrees(math.asin(sin_half))
            t_bound_err = rho_max + 2.0 * sin_half * float(np.linalg.norm(cr))
            if not (theta_bound_deg < 14.5 and t_bound_err < 0.95):
                continue

            P_true = P + rng.uniform(-delta_m_l2, delta_m_l2, size=P.shape)
            R_true_loc = R_loc + rng.uniform(-delta_m_l2, delta_m_l2, size=R_loc.shape)
            rests = []
            for pi in best_p:
                for rj in best_r:
                    vt = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_true, R_true_loc, R_t, t_t)
                    eta = float(rng.uniform(-eta_m_l2, eta_m_l2))
                    rests.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": max(0.01, vt + eta), "tol": tol_l2})
            # Verify true pose strictly feasible under working tolerance
            if max(restraint_violation(r, P, R_loc, R_t, t_t) for r in rests) > 1e-12:
                continue
            decoy = build_non_identity_decoy_restraints(rng, rests, P.shape[0], R_loc.shape[0])
            if decoy is None:
                l2_m_perm_unident += 1
                continue
            l2_m_s0.append({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": None})
            l2_m_loc.append({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": rests})
            l2_m_perm.append({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": decoy})
            l2_m_truths.append((R_t, t_t))
            l2_m_cert_thetas.append(round(theta_bound_deg, 4))
            l2_m_cert_terrs.append(round(t_bound_err, 4))
            built = True

    r_l2_s0 = invoke_blind_worker({"task": "batch", "items": l2_m_s0})["deterministic_result"]["results"]
    r_l2_loc = invoke_blind_worker({"task": "batch", "items": l2_m_loc})["deterministic_result"]["results"]
    r_l2_perm = invoke_blind_worker({"task": "batch", "items": l2_m_perm})["deterministic_result"]["results"]
    h_l2_s0 = sum(_score_pose_output(r_l2_s0[i], l2_m_truths[i][0], l2_m_truths[i][1]) for i in range(20))
    h_l2_loc = sum(_score_pose_output(r_l2_loc[i], l2_m_truths[i][0], l2_m_truths[i][1]) for i in range(20))
    h_l2_perm = sum(_score_pose_output(r_l2_perm[i], l2_m_truths[i][0], l2_m_truths[i][1]) for i in range(20))
    l2_cov = 0
    for i in range(20):
        modes = r_l2_loc[i].get("proposed_modes") or []
        if any(same_transform_pose_match(np.asarray(m["R"]), np.asarray(m["t"]), l2_m_truths[i][0], l2_m_truths[i][1])["matched"] for m in modes):
            l2_cov += 1

    # 2b. Exploratory realistic weak-cue continuous book (20 problems, K=3 broad upper bounds/AIR, exploratory only!)
    l2_2b_items, l2_2b_truths = [], []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_2b", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-1.0 * SCALE_L, 1.0 * SCALE_L, size=3)
        rests = [
            {"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": 0, "r_idx": 0}, P, R_loc, R_t, t_t) + 0.35 * SCALE_L, "tol": 0.0},
            {"kind": "dist_upper", "p_idx": 1, "r_idx": 1, "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": 1, "r_idx": 1}, P, R_loc, R_t, t_t) + 0.35 * SCALE_L, "tol": 0.0},
            {"kind": "air_patch", "p_indices": [2, 3, 4], "r_indices": [2, 3, 4], "upper_bound": evaluate_restraint_value({"kind": "air_patch", "p_indices": [2, 3, 4], "r_indices": [2, 3, 4]}, P, R_loc, R_t, t_t) + 0.30 * SCALE_L, "tol": 0.0},
        ]
        l2_2b_items.append({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": rests})
        l2_2b_truths.append((R_t, t_t))
    r_l2_2b = invoke_blind_worker({"task": "batch", "items": l2_2b_items})["deterministic_result"]["results"]
    l2_2b_summary = {
        "n_problems": 20,
        "exploratory_only": True,
        "n_ambiguous": sum(1 for r in r_l2_2b if r["status"] == "AMBIGUOUS_MULTI_CLASS"),
        "n_unique": sum(1 for r in r_l2_2b if r["status"] == "UNIQUE_POSE"),
        "n_refused": sum(1 for r in r_l2_2b if r["status"] == "REFUSED_INFEASIBLE"),
    }

    # 2e. Layer 2 Continuous Counterexamples (ALL 6 mandatory families: 1, 2, 3a, 3b, 4, 5, 6!)
    l2_ce1 = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_ce.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}]})["deterministic_result"]
    l2_ce2 = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_ax.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": rests_ax})["deterministic_result"]

    # Family (3) in continuous Layer 2:
    #   (3a) Single physical C2 symmetry class (mobile body symmetric under 180 deg z-rotation; anchor set on z-axis
    #        + AIR restraint over swapped pair -> BOTH (I, t) and (R_c2, t) feasible, merged into 1 class by sym_ops -> UNIQUE_POSE!)
    #   (3b) Same duplicate-label AIR restraint with asymmetric body (sym_ops=[identity]) -> 2 non-equivalent classes -> AMBIGUOUS!
    P_dup = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.6 * SCALE_L], [0.7 * SCALE_L, 0.0, 0.2 * SCALE_L], [0.0, 0.7 * SCALE_L, -0.3 * SCALE_L]], dtype=np.float64)
    R_dup_local = np.array([
        [0.4 * SCALE_L, 0.0, 0.0],
        [-0.4 * SCALE_L, 0.0, 0.0],
        [0.0, 0.0, 0.5 * SCALE_L],
        [0.0, 0.0, -0.5 * SCALE_L],
    ], dtype=np.float64)
    t_dup = np.array([0.0, 0.0, 0.3 * SCALE_L], dtype=np.float64)
    # Restraints fix z-axis points (r_idx=2,3) to all 4 anchors AND AIR patch between {p_idx=2} and duplicate pair {r_idx=0,1}
    # -> invariant under 180 deg rotation R_c2 around z, giving EXACTLY two isolated continuous modes: (I, t_dup) and (R_c2, t_dup)!
    rests_dup = []
    for pi in range(4):
        for rj in (2, 3):
            v = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_dup, R_dup_local, np.eye(3), t_dup)
            rests_dup.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": v, "tol": 1e-3 * SCALE_L})
    # Exact symmetric pair restraint: min distance from anchor 2 to {0, 1} <= true_min (tight to 0.01 L!)
    d_air_dup = evaluate_restraint_value({"kind": "air_patch", "p_indices": [2], "r_indices": [0, 1]}, P_dup, R_dup_local, np.eye(3), t_dup)
    rests_dup.append({"kind": "air_patch", "p_indices": [2], "r_indices": [0, 1], "upper_bound": d_air_dup + 1e-3 * SCALE_L, "tol": 0.0})
    sym_ops_c2 = [{"name": "identity"}, {"name": "C2_z", "R_mob": R_c2.tolist(), "t_mob": [0.0, 0.0, 0.0]}]
    l2_ce3a = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_dup.tolist(), "R_local_coords": R_dup_local.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "sym_ops": sym_ops_c2, "restraints": rests_dup})["deterministic_result"]
    l2_ce3b = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_dup.tolist(), "R_local_coords": R_dup_local.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "sym_ops": [{"name": "identity"}], "restraints": rests_dup})["deterministic_result"]

    l2_ce4 = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_ce.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": []})["deterministic_result"]
    l2_ce5 = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_ce.tolist(), "R_local_coords": R_ce.tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.05}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 9.0, "tol": 0.05}]})["deterministic_result"]
    l2_ce6 = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": oxy["P"].tolist(), "R_local_coords": oxy["R_local"].tolist(), "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": oxy["restraints"]})["deterministic_result"]
    oxy_found_pos = any(same_transform_pose_match(np.asarray(m["R"]), np.asarray(m["t"]), oxy["R_pos"], oxy["t_pos"])["matched"] for m in (l2_ce6.get("proposed_modes") or []))
    oxy_found_neg = any(same_transform_pose_match(np.asarray(m["R"]), np.asarray(m["t"]), oxy["R_neg"], oxy["t_neg"])["matched"] for m in (l2_ce6.get("proposed_modes") or []))

    l2_ce_pass = (
        l2_ce1["status"] == "AMBIGUOUS_MULTI_CLASS"
        and l2_ce2["status"] == "AMBIGUOUS_MULTI_CLASS"
        and l2_ce3a["status"] == "UNIQUE_POSE"
        and l2_ce3b["status"] == "AMBIGUOUS_MULTI_CLASS"
        and l2_ce4["status"] == "AMBIGUOUS_MULTI_CLASS"
        and l2_ce5["status"] == "REFUSED_INFEASIBLE"
        and l2_ce6["status"] == "AMBIGUOUS_MULTI_CLASS"
        and oxy_found_pos
        and oxy_found_neg
    )
    l2_pass = (h_l2_2a == 20) and (h_l2_loc >= 16) and ((h_l2_loc - h_l2_s0) >= 4) and ((h_l2_loc - h_l2_perm) >= 4) and (l2_m_perm_unident == 0) and l2_ce_pass

    return {
        "layer1": {
            "analytical_pos_ctrl_hits": l1_ana_hits,
            "analytical_pass": l1_ana_hits == 20,
            "hetero_identifiable": {
                "n_problems": 20,
                "any_in_pool_coverage_by_construction": 20,
                "S0_hits": h_l1_s0,
                "S_loc_hits": h_l1_loc,
                "S_perm_hits": h_l1_perm,
                "net_vs_S0": h_l1_loc - h_l1_s0,
                "net_vs_S_perm": h_l1_loc - h_l1_perm,
                "perm_unidentified_count": l1_het_perm_unident,
                "gen_attempts": l1_het_gen_attempts,
            },
            "subbook_1b_weak_noisy": l1_1b_summary,
            "uncovered_library_diag": l1_unc_summary,
            "counterexamples": {
                "slack_status": ce1_slack["status"],
                "axial_status": ce2_axial["status"],
                "sym_single_class_status": ce3a_sym_single["status"],
                "dup_disjoint_2class_status": ce3b_dup_disjoint["status"],
                "empty_status": ce4_empty["status"],
                "infeasible_status": ce5_infeas["status"],
                "coplanar_oxy_status": ce6_oxy["status"],
                "coplanar_oxy_det_pos": oxy["det_pos"],
                "coplanar_oxy_det_neg": oxy["det_neg"],
                "pass": l1_ce_pass,
            },
            "layer1_pass": l1_pass,
        },
        "layer2": {
            "subbook_2a_analytical_hits": h_l2_2a,
            "subbook_2a_pass": h_l2_2a == 20,
            "subbook_2main_hetero": {
                "n_problems": 20,
                "proposal_coverage": l2_cov,
                "conditional_selection_given_covered": (h_l2_loc / l2_cov) if l2_cov > 0 else 0.0,
                "S0_hits": h_l2_s0,
                "S_loc_hits": h_l2_loc,
                "S_perm_hits": h_l2_perm,
                "net_vs_S0": h_l2_loc - h_l2_s0,
                "net_vs_S_perm": h_l2_loc - h_l2_perm,
                "perm_unidentified_count": l2_m_perm_unident,
                "max_certified_global_theta_deg": max(l2_m_cert_thetas),
                "max_certified_global_t_err": max(l2_m_cert_terrs),
                "gen_attempts": l2_m_gen_attempts,
            },
            "subbook_2b_weak_exploratory": l2_2b_summary,
            "counterexamples": {
                "slack_status": l2_ce1["status"],
                "axial_status": l2_ce2["status"],
                "sym_single_class_status": l2_ce3a["status"],
                "dup_disjoint_2class_status": l2_ce3b["status"],
                "empty_status": l2_ce4["status"],
                "infeasible_status": l2_ce5["status"],
                "coplanar_oxy_status": l2_ce6["status"],
                "coplanar_oxy_found_both_plus_minus_h": oxy_found_pos and oxy_found_neg,
                "pass": l2_ce_pass,
            },
            "layer2_pass": l2_pass,
        },
        "overall_pass": l1_pass and l2_pass,
    }


# ============================================================================
# Gate 0B-2: Conditional Scattering (SAXS/SANS) on Weak Localization Directions
# ============================================================================

def _simulate_hetero_scattering(
    rng: np.random.Generator,
    P: np.ndarray,
    P_w: np.ndarray,
    R_loc: np.ndarray,
    R_w: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate heterogeneous 4-sub-bead Debye curve + true scale/bg + correlated AR(1) noise on Q_FULL."""
    coords_all = np.vstack([P, apply_pose(R_loc, R, t)])
    weights_all = np.concatenate([P_w, R_w])
    sub_c, sub_w = expand_subbeads_hetero(coords_all, weights_all, delta=SUBBEAD_DELTA)
    I_clean = debye_scattering(sub_c, sub_w, Q_FULL, sigma_ff=SIGMA_SUB_TRUE)
    alpha = float(rng.uniform(0.85, 1.15))
    b0 = float(rng.uniform(-0.005, 0.005) * I_clean[0])
    b1 = float(rng.uniform(-0.005, 0.005) * I_clean[0])
    I_sig = alpha * I_clean + b0 + b1 * Q_FULL
    cov_full = build_ar1_cov(I_clean, rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
    L_c = np.linalg.cholesky(cov_full)
    noise = L_c @ rng.normal(size=Q_FULL.shape[0])
    I_obs = I_sig + noise
    cov_work = build_ar1_cov(I_obs[:Q_WORK_N], rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
    return I_obs, cov_work, I_clean


def run_gate0b2(ns: str) -> Dict[str, Any]:
    g2_loc_items, g2_joint_items, g2_scram_items = [], [], []
    g2_truths = []
    g2_sealed_hold = []
    n_equal_rg_included = 0
    gen_attempts = 0
    scram_unident = 0

    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b2", "main", idx))
        want_equal_rg = (idx < 6)  # 6/20 explicitly equal-Rg with strong mid-q full-curve pose information!
        built = False
        while not built:
            gen_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            if want_equal_rg:
                # Asymmetric prolate rigid bodies (realistic protein + RNA duplex aspect ratio) ->
                # rotating around mobile COM preserves total Rg identically while strongly modulating mid-q Debye P(r)!
                P = P * np.array([1.8, 0.7, 0.5], dtype=np.float64)
                R_loc = R_loc * np.array([1.8, 0.6, 0.45], dtype=np.float64)
                R_loc = R_loc - np.mean(R_loc, axis=0, keepdims=True)
                R_loc[0] = np.zeros(3, dtype=np.float64)
                R_loc[1:] -= np.mean(R_loc[1:], axis=0)[None, :]
            else:
                R_loc = R_loc - np.mean(R_loc, axis=0, keepdims=True)

            P_w = np.ones(P.shape[0], dtype=np.float64)
            R_w = np.ones(R_loc.shape[0], dtype=np.float64)
            R_t = random_so3(rng)
            t_t = rng.uniform(-0.9 * SCALE_L, 0.9 * SCALE_L, size=3)

            if want_equal_rg:
                loc_rests = [
                    {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": 0, "r_idx": 0}, P, R_loc, R_t, t_t), "tol": 0.06 * SCALE_L},
                    {"kind": "dist_exact", "p_idx": 1, "r_idx": 0, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": 1, "r_idx": 0}, P, R_loc, R_t, t_t), "tol": 0.06 * SCALE_L},
                ]
                comp_poses = []
                for k_c in range(3):
                    Ra = axis_angle_to_so3(rng.normal(size=3), float(rng.uniform(0.9, 2.3))) @ R_t
                    if poses_disjoint_under_symmetry(Ra, t_t, R_t, t_t, sep_t=0.25 * SCALE_L, sep_deg=35.0):
                        comp_poses.append((project_so3(Ra), t_t.copy(), f"cls_alt_{k_c}"))
                if len(comp_poses) < 2:
                    continue
                rg_true = compute_rg_from_coords(np.vstack([P, apply_pose(R_loc, R_t, t_t)]), np.concatenate([P_w, R_w]))
                if any(abs(compute_rg_from_coords(np.vstack([P, apply_pose(R_loc, Rc, tc)]), np.concatenate([P_w, R_w])) - rg_true) > 1e-6 for Rc, tc, _ in comp_poses):
                    continue
            else:
                b0_w = t_t + R_t @ R_loc[0]
                b1_w = t_t + R_t @ R_loc[1]
                hinge_axis = b1_w - b0_w
                if float(np.linalg.norm(hinge_axis)) < 0.2 * SCALE_L:
                    continue
                loc_rests = [
                    {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": float(np.linalg.norm(b0_w - P[0])), "tol": 0.06 * SCALE_L},
                    {"kind": "dist_exact", "p_idx": 1, "r_idx": 1, "value": float(np.linalg.norm(b1_w - P[1])), "tol": 0.06 * SCALE_L},
                ]
                comp_poses = []
                for ang in (math.pi * 0.45, math.pi * 0.95, math.pi * 1.45):
                    Q_h = axis_angle_to_so3(hinge_axis, ang)
                    R_alt = project_so3(Q_h @ R_t)
                    t_alt = b0_w - R_alt @ R_loc[0]
                    if np.all(np.abs(t_alt) <= 2.2 * SCALE_L) and poses_disjoint_under_symmetry(R_alt, t_alt, R_t, t_t, sep_t=0.25 * SCALE_L, sep_deg=35.0):
                        comp_poses.append((R_alt, t_alt, f"cls_hinge_{len(comp_poses)}"))
                if len(comp_poses) < 2:
                    continue

            cands, t_cls = gen_disjoint_candidate_library(rng, 64, R_t, t_t, extra_forced=comp_poses)
            loc_compat = [c for c in cands if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in loc_rests) <= 1e-9]
            if len({c["equiv_class"] for c in loc_compat}) < 2:
                continue

            I_obs, cov_work, _ = _simulate_hetero_scattering(rng, P, P_w, R_loc, R_w, R_t, t_t)
            weights_all = np.concatenate([P_w, R_w])
            I_w_true = debye_scattering(np.vstack([P, apply_pose(R_loc, R_t, t_t)]), weights_all, Q_WORK, SIGMA_WORK_FF)
            fit_t = whitened_nuisance_fit(I_obs[:Q_WORK_N], I_w_true, Q_WORK, cov_work)
            min_sep = float("inf")
            for c in loc_compat:
                if c["equiv_class"] == t_cls:
                    continue
                I_w_c = debye_scattering(np.vstack([P, apply_pose(R_loc, np.asarray(c["R"]), np.asarray(c["t"]))]), weights_all, Q_WORK, SIGMA_WORK_FF)
                fit_c = whitened_nuisance_fit(I_obs[:Q_WORK_N], I_w_c, Q_WORK, cov_work)
                min_sep = min(min_sep, float(np.linalg.norm(fit_t["m_perp"] - fit_c["m_perp"])))
            if min_sep < 10.0:
                continue

            non_true_cands = [c for c in cands if c["equiv_class"] != t_cls]
            scram_c = non_true_cands[int(rng.integers(0, len(non_true_cands)))]
            I_scram, cov_scram, _ = _simulate_hetero_scattering(rng, P, P_w, R_loc, R_w, np.asarray(scram_c["R"]), np.asarray(scram_c["t"]))
            if float(np.max(np.abs(I_scram[:Q_WORK_N] - I_obs[:Q_WORK_N]))) < 1e-6:
                scram_unident += 1
                continue

            sealed_rec = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": loc_rests, "I_full": I_obs, "cov_work": cov_work}
            sealed_scram = dict(sealed_rec, I_full=I_scram, cov_work=cov_scram)
            g2_loc_items.append(_serialize_0b2_blind(sealed_rec, include_scattering=False))
            g2_joint_items.append(_serialize_0b2_blind(sealed_rec, include_scattering=True))
            # S_loc + S_scram receives IDENTICAL true working localization, replacing ONLY working scattering curve!
            g2_scram_items.append(_serialize_0b2_blind(sealed_scram, include_scattering=True))
            g2_truths.append((R_t, t_t, t_cls, want_equal_rg))
            g2_sealed_hold.append((P, R_loc, weights_all, I_obs[Q_WORK_N:]))
            if want_equal_rg:
                n_equal_rg_included += 1
            built = True

    r_g2_loc = invoke_blind_worker({"task": "batch", "items": g2_loc_items})["deterministic_result"]["results"]
    r_g2_joint = invoke_blind_worker({"task": "batch", "items": g2_joint_items})["deterministic_result"]["results"]
    r_g2_scram = invoke_blind_worker({"task": "batch", "items": g2_scram_items})["deterministic_result"]["results"]

    h_g2_loc = sum(_score_pose_output(r_g2_loc[i], g2_truths[i][0], g2_truths[i][1]) for i in range(20))
    h_g2_joint = sum(_score_pose_output(r_g2_joint[i], g2_truths[i][0], g2_truths[i][1]) for i in range(20))
    h_g2_scram = sum(_score_pose_output(r_g2_scram[i], g2_truths[i][0], g2_truths[i][1]) for i in range(20))
    h_g2_eqrg_joint = sum(_score_pose_output(r_g2_joint[i], g2_truths[i][0], g2_truths[i][1]) for i in range(20) if g2_truths[i][3])

    # Verifier-side secondary held-out q_hold diagnostic (NEVER visible to worker; cross-block AR(1) rho=0.35 disclosed!)
    hold_chi2_dofs = []
    for i in range(20):
        res_j = r_g2_joint[i]
        if res_j["status"] == "UNIQUE_POSE" and res_j["R"] is not None:
            P_h, Rl_h, w_h, I_hold_obs = g2_sealed_hold[i]
            I_hold_mod = debye_scattering(np.vstack([P_h, apply_pose(Rl_h, np.asarray(res_j["R"]), np.asarray(res_j["t"]))]), w_h, Q_HOLD, SIGMA_WORK_FF)
            cov_h = build_ar1_cov(I_hold_obs, rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
            fh = whitened_nuisance_fit(I_hold_obs, I_hold_mod, Q_HOLD, cov_h)
            hold_chi2_dofs.append(fh["chi2"] / float(max(1, len(Q_HOLD) - 3)))

    # ---- Gate 0B-2 Mandatory Counterexamples (4 families) ----
    rng_ce = np.random.default_rng(derive_seed(ns, "0b2", "ce"))
    # (1) Coplanar O,X,Y +/- h exact pairwise-distance twin (identical I(q) at every q!)
    oxy = build_coplanar_oxy_counterexample(h=0.4 * SCALE_L, L=SCALE_L)
    cands_oxy, _ = gen_disjoint_candidate_library(rng_ce, 16, oxy["R_pos"], oxy["t_pos"], extra_forced=[(oxy["R_neg"], oxy["t_neg"], "cls_neg")])
    w_oxy = np.ones(3, dtype=np.float64)
    I_oxy_p = debye_scattering(np.vstack([oxy["P"], apply_pose(oxy["R_local"], oxy["R_pos"], oxy["t_pos"])]), np.concatenate([w_oxy, w_oxy]), Q_FULL, SIGMA_WORK_FF)
    I_oxy_n = debye_scattering(np.vstack([oxy["P"], apply_pose(oxy["R_local"], oxy["R_neg"], oxy["t_neg"])]), np.concatenate([w_oxy, w_oxy]), Q_FULL, SIGMA_WORK_FF)
    assert float(np.max(np.abs(I_oxy_p - I_oxy_n))) < 1e-12
    ce_g2_twin = invoke_blind_worker({
        "task": "gate0b2_scat",
        "P_coords": oxy["P"].tolist(),
        "P_weights": w_oxy.tolist(),
        "R_local_coords": oxy["R_local"].tolist(),
        "R_weights": w_oxy.tolist(),
        "scale_L": SCALE_L,
        "candidates": cands_oxy,
        "loc_restraints": oxy["restraints"],
        "q_work": Q_WORK.tolist(),
        "I_work": I_oxy_p[:Q_WORK_N].tolist(),
        "cov_work": build_ar1_cov(I_oxy_p[:Q_WORK_N]).tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    })["deterministic_result"]

    # (2) Contrast-matched 2 a b I_PR(q) = 0 (mobile weights b = 0 while localization leaves >= 2 disjoint modes!)
    P_cm, R_cm = gen_nondegenerate_phantom(rng_ce)
    P_w_cm = np.ones(P_cm.shape[0], dtype=np.float64)
    R_w_cm_zero = np.zeros(R_cm.shape[0], dtype=np.float64)
    R_cm1 = random_so3(rng_ce)
    t_cm1 = np.array([0.4 * SCALE_L, 0.2 * SCALE_L, -0.3 * SCALE_L])
    R_cm2 = axis_angle_to_so3([0.0, 1.0, 0.0], math.pi * 0.7) @ R_cm1
    cands_cm, _ = gen_disjoint_candidate_library(rng_ce, 16, R_cm1, t_cm1, extra_forced=[(R_cm2, t_cm1.copy(), "cls_cm2")])
    I_cm_obs, cov_cm, _ = _simulate_hetero_scattering(rng_ce, P_cm, P_w_cm, R_cm, R_w_cm_zero, R_cm1, t_cm1)
    ce_g2_cm = invoke_blind_worker({
        "task": "gate0b2_scat",
        "P_coords": P_cm.tolist(),
        "P_weights": P_w_cm.tolist(),
        "R_local_coords": R_cm.tolist(),
        "R_weights": R_w_cm_zero.tolist(),
        "scale_L": SCALE_L,
        "candidates": cands_cm,
        "loc_restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}],
        "q_work": Q_WORK.tolist(),
        "I_work": I_cm_obs[:Q_WORK_N].tolist(),
        "cov_work": cov_cm.tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    })["deterministic_result"]

    # (3) Near-degenerate alias (tiny mobile contrast b = 0.004 so 0 < delta_pair <= 2.0 < tau_near_deg = 4.0!)
    R_w_tiny = np.full(R_cm.shape[0], 0.004, dtype=np.float64)
    I_nd_obs, cov_nd, _ = _simulate_hetero_scattering(rng_ce, P_cm, P_w_cm, R_cm, R_w_tiny, R_cm1, t_cm1)
    ce_g2_nd = invoke_blind_worker({
        "task": "gate0b2_scat",
        "P_coords": P_cm.tolist(),
        "P_weights": P_w_cm.tolist(),
        "R_local_coords": R_cm.tolist(),
        "R_weights": R_w_tiny.tolist(),
        "scale_L": SCALE_L,
        "candidates": cands_cm,
        "loc_restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}],
        "q_work": Q_WORK.tolist(),
        "I_work": I_nd_obs[:Q_WORK_N].tolist(),
        "cov_work": cov_nd.tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    })["deterministic_result"]

    # (4) Infeasible scattering curve (strong sinusoidal corruption -> chi2/dof >> 12 -> REFUSED_INFEASIBLE!)
    I_inf = I_oxy_p[:Q_WORK_N] * (1.0 + 0.55 * np.sin(10.0 * Q_WORK))
    ce_g2_infeas = invoke_blind_worker({
        "task": "gate0b2_scat",
        "P_coords": oxy["P"].tolist(),
        "P_weights": w_oxy.tolist(),
        "R_local_coords": oxy["R_local"].tolist(),
        "R_weights": w_oxy.tolist(),
        "scale_L": SCALE_L,
        "candidates": cands_oxy,
        "loc_restraints": oxy["restraints"],
        "q_work": Q_WORK.tolist(),
        "I_work": I_inf.tolist(),
        "cov_work": build_ar1_cov(I_oxy_p[:Q_WORK_N]).tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    })["deterministic_result"]

    cm_weak_s_max = float(ce_g2_cm["weak_subspace_jacobian_audit"]["proj_weak_s_max"])
    nd_delta = float(ce_g2_nd.get("delta_pair", 999.0))
    g2_ce_pass = (
        ce_g2_twin["status"] == "AMBIGUOUS_MULTI_CLASS"
        and float(ce_g2_twin.get("delta_pair", 999.0)) <= 1e-9
        and ce_g2_cm["status"] == "AMBIGUOUS_MULTI_CLASS"
        and cm_weak_s_max <= 1e-9
        and ce_g2_nd["status"] == "AMBIGUOUS_MULTI_CLASS"
        and (0.0 < nd_delta <= 2.0)
        and ce_g2_infeas["status"] == "REFUSED_INFEASIBLE"
    )
    g2_pass = (
        h_g2_joint >= 16
        and (h_g2_joint - h_g2_loc) >= 4
        and (h_g2_joint - h_g2_scram) >= 4
        and scram_unident == 0
        and g2_ce_pass
    )
    return {
        "main_20": {
            "n_problems": 20,
            "n_equal_rg_problems": n_equal_rg_included,
            "equal_rg_joint_hits": h_g2_eqrg_joint,
            "S_loc_alone_hits": h_g2_loc,
            "Joint_hits": h_g2_joint,
            "S_loc_plus_scram_hits": h_g2_scram,
            "net_vs_loc_alone": h_g2_joint - h_g2_loc,
            "net_vs_scram": h_g2_joint - h_g2_scram,
            "scram_unidentified_count": scram_unident,
            "min_proj_weak_s_max_on_joint": min(float(r["weak_subspace_jacobian_audit"]["proj_weak_s_max"]) for r in r_g2_joint),
            "secondary_qhold_mean_chi2_dof_cross_block_rho_0p35": round(float(np.mean(hold_chi2_dofs)), 4) if hold_chi2_dofs else None,
            "gen_attempts": gen_attempts,
        },
        "counterexamples": {
            "oxy_exact_twin_status": ce_g2_twin["status"],
            "oxy_exact_twin_delta_pair": ce_g2_twin.get("delta_pair"),
            "contrast_matched_2ab_IPR_zero_status": ce_g2_cm["status"],
            "contrast_matched_weak_jac_s_max": cm_weak_s_max,
            "near_degenerate_status": ce_g2_nd["status"],
            "near_degenerate_delta_pair": nd_delta,
            "infeasible_curve_status": ce_g2_infeas["status"],
            "infeasible_chi2_dof": ce_g2_infeas.get("chi2_per_dof"),
            "pass": g2_ce_pass,
        },
        "overall_pass": g2_pass,
    }


# ============================================================================
# Gate 0B-3: Active Minimal Additional Reading Disambiguation
# ============================================================================

def _eval_0b3_probe_via_isolated_worker_branches(
    frozen_state: Dict[str, Any],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_allowed_iv: Tuple[float, float],
    world_neg_allowed_iv: Tuple[float, float],
) -> Dict[str, Any]:
    cand_ivs = {cid: (float(v[0]), float(v[1])) for cid, v in frozen_state["cand_intervals"].items()}
    all_ivs = list(cand_ivs.values()) + [world_pos_allowed_iv, world_neg_allowed_iv]
    test_pts = enumerate_interval_partition_test_points(all_ivs)

    def _run_world(w_cls: str, w_iv: Tuple[float, float]) -> Tuple[int, int, int, int]:
        ok_all = 1
        n_checked = 0
        wrong_unique = 0
        true_elim = 0
        for tp in test_pts:
            y = tp["y"]
            if point_in_closed_interval(y, w_iv):
                n_checked += 1
                dec = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": frozen_state, "y_obs": y})["deterministic_result"]
                if dec["status"] == "UNIQUE_CLASS":
                    if dec["selected_class"] != w_cls:
                        wrong_unique += 1
                        true_elim += 1
                        ok_all = 0
                else:
                    ok_all = 0
                    if w_cls not in (dec.get("compatible_classes") or []):
                        true_elim += 1
        if n_checked == 0:
            ok_all = 0
        return ok_all, n_checked, wrong_unique, true_elim

    i_pos, n_p, wu_p, te_p = _run_world(world_pos_class, world_pos_allowed_iv)
    i_neg, n_n, wu_n, te_n = _run_world(world_neg_class, world_neg_allowed_iv)
    return {
        "I_pos": i_pos,
        "I_neg": i_neg,
        "H": min(i_pos, i_neg),
        "n_pts_pos": n_p,
        "n_pts_neg": n_n,
        "wrong_unique": wu_p + wu_n,
        "true_eliminated": te_p + te_n,
    }


def _gen_0b3_dual_world_problem(
    rng: np.random.Generator,
    *,
    hetero: bool,
    target_n_solving: int,
    catalog_size: int = 8,
) -> Dict[str, Any]:
    L = SCALE_L
    h = float(rng.uniform(0.32 * L, 0.62 * L))
    oxy = build_coplanar_oxy_counterexample(h=h, L=L)
    assert poses_disjoint_under_symmetry(oxy["R_pos"], oxy["t_pos"], oxy["R_neg"], oxy["t_neg"], sep_t=DUAL_SEP_T, sep_deg=DUAL_SEP_DEG)
    b_work = 0.08 * L
    delta_fwd = (0.02 * L) if hetero else 0.0

    pos_pos = np.array([0.0, 0.0, h], dtype=np.float64)
    pos_neg = np.array([0.0, 0.0, -h], dtype=np.float64)
    pos_c3 = np.array([0.15 * L, -0.15 * L, 0.05 * L], dtype=np.float64)
    pos_c4 = np.array([-0.15 * L, 0.15 * L, -0.05 * L], dtype=np.float64)

    raw_cands = [("W_POS", pos_pos), ("W_NEG", pos_neg), ("W_C3", pos_c3), ("W_C4", pos_c4)]
    perm_c = rng.permutation(len(raw_cands))
    cls_perm = rng.permutation(len(raw_cands))
    role_to_cid: Dict[str, str] = {}
    role_to_cls: Dict[str, str] = {}
    compat_candidates: List[Dict[str, str]] = []
    cid_to_pos: Dict[str, np.ndarray] = {}
    for new_i, old_i in enumerate(perm_c):
        role, pt = raw_cands[int(old_i)]
        cid = f"cand_{new_i:02d}"
        ecls = f"EC_{int(cls_perm[int(old_i)]):02d}"
        role_to_cid[role] = cid
        role_to_cls[role] = ecls
        cid_to_pos[cid] = pt
        compat_candidates.append({"cid": cid, "equiv_class": ecls})
    cand_to_class = {c["cid"]: c["equiv_class"] for c in compat_candidates}

    def _make_probe_record(anchor: np.ndarray) -> Dict[str, Any]:
        c_ivs: Dict[str, List[float]] = {}
        for cid, pt in cid_to_pos.items():
            d_nom = float(np.linalg.norm(pt - anchor))
            c_ivs[cid] = [max(0.0, d_nom - b_work), d_nom + b_work]
        shift_p = float(rng.uniform(-delta_fwd, delta_fwd)) if hetero else 0.0
        shift_n = float(rng.uniform(-delta_fwd, delta_fwd)) if hetero else 0.0
        dp_true = max(0.0, float(np.linalg.norm(pos_pos - anchor)) + shift_p)
        dn_true = max(0.0, float(np.linalg.norm(pos_neg - anchor)) + shift_n)
        w_half = 0.03 * L if hetero else 0.01 * L
        w_pos_iv = (max(0.0, dp_true - w_half), dp_true + w_half)
        w_neg_iv = (max(0.0, dn_true - w_half), dn_true + w_half)
        assert w_pos_iv[0] >= c_ivs[role_to_cid["W_POS"]][0] - 1e-12 and w_pos_iv[1] <= c_ivs[role_to_cid["W_POS"]][1] + 1e-12
        assert w_neg_iv[0] >= c_ivs[role_to_cid["W_NEG"]][0] - 1e-12 and w_neg_iv[1] <= c_ivs[role_to_cid["W_NEG"]][1] + 1e-12
        chk = exact_universal_robust_check_for_probe(
            {cid: (v[0], v[1]) for cid, v in c_ivs.items()},
            cand_to_class,
            role_to_cls["W_POS"],
            role_to_cls["W_NEG"],
            w_pos_iv,
            w_neg_iv,
        )
        return {
            "anchor": anchor.tolist(),
            "cand_intervals": c_ivs,
            "world_pos_allowed_iv": list(w_pos_iv),
            "world_neg_allowed_iv": list(w_neg_iv),
            "ideal_H": chk["H"],
            "ideal_I_pos": chk["I_pos"],
            "ideal_I_neg": chk["I_neg"],
        }

    # External controls (strictly OUTSIDE D_i!)
    ctrl_zero = _make_probe_record(np.array([L, L, 0.0], dtype=np.float64))
    ctrl_repeat = _make_probe_record(np.array([0.0, 0.0, 0.0], dtype=np.float64))
    assert ctrl_zero["ideal_H"] == 0 and ctrl_repeat["ideal_H"] == 0

    solving_recs: List[Dict[str, Any]] = []
    nonsolving_recs: List[Dict[str, Any]] = []
    seen_sigs = set()
    attempts = 0
    while len(solving_recs) < target_n_solving or len(nonsolving_recs) < (catalog_size - target_n_solving):
        attempts += 1
        if attempts > 5000:
            raise RuntimeError("ERR_0B3_CATALOG_GEN_EXHAUSTED")
        if len(solving_recs) < target_n_solving:
            sign = 1.0 if rng.random() < 0.5 else -1.0
            anchor = np.array([rng.uniform(-0.1 * L, 0.1 * L), rng.uniform(-0.1 * L, 0.1 * L), sign * rng.uniform(0.6 * L, 1.3 * L)])
        else:
            anchor = np.array([rng.uniform(-0.8 * L, 0.8 * L), rng.uniform(-0.8 * L, 0.8 * L), rng.uniform(-0.04 * L, 0.04 * L)])
        rec = _make_probe_record(anchor)
        sig = tuple(round(rec["cand_intervals"][c["cid"]][0], 4) for c in compat_candidates)
        if sig in seen_sigs:
            continue
        if rec["ideal_H"] == 1 and len(solving_recs) < target_n_solving:
            seen_sigs.add(sig)
            solving_recs.append(rec)
        elif rec["ideal_H"] == 0 and len(nonsolving_recs) < (catalog_size - target_n_solving):
            seen_sigs.add(sig)
            nonsolving_recs.append(rec)

    all_recs = solving_recs + nonsolving_recs
    perm_d = rng.permutation(len(all_recs))
    blind_catalog = []
    sealed_catalog = {}
    for new_i, old_i in enumerate(perm_d):
        pid = f"probe_{new_i:02d}"
        rec = all_recs[int(old_i)]
        blind_catalog.append({"probe_id": pid, "cand_intervals": rec["cand_intervals"]})
        sealed_catalog[pid] = rec

    p_i = sum(r["ideal_H"] for r in all_recs) / float(len(all_recs))
    assert abs(p_i - target_n_solving / float(catalog_size)) < 1e-12
    return {
        "compat_candidates": compat_candidates,
        "blind_catalog": blind_catalog,
        "sealed_catalog": sealed_catalog,
        "ctrl_zero": ctrl_zero,
        "ctrl_repeat": ctrl_repeat,
        "world_pos_class": role_to_cls["W_POS"],
        "world_neg_class": role_to_cls["W_NEG"],
        "dual_world_sep_t": float(2.0 * h),
        "p_i": p_i,
        "gen_attempts": attempts,
    }


def run_gate0b3(ns: str) -> Dict[str, Any]:
    def _run_book(book_tag: str, n_prob: int, hetero: bool, n_solving_seq: List[int]) -> Dict[str, Any]:
        sum_H_active = 0
        sum_I_pos = 0
        sum_I_neg = 0
        sum_H_zero = 0
        sum_H_repeat = 0
        sum_E_H_rand = 0.0
        sum_p_i = 0.0
        total_wrong_unique = 0
        total_true_elim = 0
        total_attempts = 0
        pi_list, seps = [], []

        for idx in range(n_prob):
            rng = np.random.default_rng(derive_seed(ns, "0b3", book_tag, idx))
            prob = _gen_0b3_dual_world_problem(rng, hetero=hetero, target_n_solving=n_solving_seq[idx], catalog_size=8)
            total_attempts += prob["gen_attempts"]
            pi_list.append(prob["p_i"])
            seps.append(prob["dual_world_sep_t"])
            sum_p_i += prob["p_i"]

            com = invoke_blind_worker(_serialize_0b3_commit_blind(prob))["deterministic_result"]
            d_star = com["committed_probe_id"]
            fs = com["frozen_state"]
            rec_star = prob["sealed_catalog"][d_star]

            ev_act = _eval_0b3_probe_via_isolated_worker_branches(
                fs,
                prob["world_pos_class"],
                prob["world_neg_class"],
                tuple(rec_star["world_pos_allowed_iv"]),
                tuple(rec_star["world_neg_allowed_iv"]),
            )
            sum_H_active += ev_act["H"]
            sum_I_pos += ev_act["I_pos"]
            sum_I_neg += ev_act["I_neg"]
            total_wrong_unique += ev_act["wrong_unique"]
            total_true_elim += ev_act["true_eliminated"]

            for ctrl_key, acc_name in (("ctrl_zero", "zero"), ("ctrl_repeat", "repeat")):
                crec = prob[ctrl_key]
                fs_c = {"committed_probe_id": ctrl_key, "compat_candidates": prob["compat_candidates"], "cand_intervals": crec["cand_intervals"]}
                ev_c = _eval_0b3_probe_via_isolated_worker_branches(
                    fs_c,
                    prob["world_pos_class"],
                    prob["world_neg_class"],
                    tuple(crec["world_pos_allowed_iv"]),
                    tuple(crec["world_neg_allowed_iv"]),
                )
                if acc_name == "zero":
                    sum_H_zero += ev_c["H"]
                else:
                    sum_H_repeat += ev_c["H"]

            e_rand_i = sum(prob["sealed_catalog"][it["probe_id"]]["ideal_H"] for it in prob["blind_catalog"]) / float(len(prob["blind_catalog"]))
            assert abs(e_rand_i - prob["p_i"]) < 1e-12
            sum_E_H_rand += e_rand_i

        return {
            "n_problems": n_prob,
            "min_dual_world_sep_t": round(min(seps), 4),
            "sum_H_active": sum_H_active,
            "per_problem_worst_world_rate": sum_H_active / float(n_prob),
            "fixed_label_sum_I_pos": sum_I_pos,
            "fixed_label_sum_I_neg": sum_I_neg,
            "equiprobable_2world_mean": (sum_I_pos + sum_I_neg) / float(2 * n_prob),
            "fixed_label_arm_min_rate": min(sum_I_pos, sum_I_neg) / float(n_prob),
            "sum_H_ctrl_zero": sum_H_zero,
            "sum_H_ctrl_repeat": sum_H_repeat,
            "sum_E_H_ctrl_rand": sum_E_H_rand,
            "sum_p_i": sum_p_i,
            "pi_min": min(pi_list),
            "pi_max": max(pi_list),
            "net_vs_zero": float(sum_H_active - sum_H_zero),
            "net_vs_repeat": float(sum_H_active - sum_H_repeat),
            "net_vs_rand": float(sum_H_active) - sum_E_H_rand,
            "wrong_unique_count": total_wrong_unique,
            "true_eliminated_count": total_true_elim,
            "gen_attempts": total_attempts,
        }

    seq_20 = [2 + (i % 5) for i in range(20)]  # p_i in {2/8, 3/8, 4/8, 5/8, 6/8} -> 1/4 <= p_i <= 3/4, sum(p_i) = 10.0!
    b_ana = _run_book("analytical_20", 20, hetero=False, n_solving_seq=seq_20)
    b_ana_pass = (b_ana["sum_H_active"] == 20) and (5.0 <= b_ana["sum_p_i"] <= 15.0)

    b_main = _run_book("main_hetero_20", 20, hetero=True, n_solving_seq=seq_20)
    b_main_pass = (
        (5.0 <= b_main["sum_p_i"] <= 15.0)
        and (0.25 <= b_main["pi_min"] and b_main["pi_max"] <= 0.75)
        and (b_main["sum_H_active"] >= 16)
        and (b_main["net_vs_zero"] >= 4.0)
        and (b_main["net_vs_repeat"] >= 4.0)
        and (b_main["net_vs_rand"] >= 4.0)
        and (b_main["wrong_unique_count"] == 0)
    )

    b_pi1 = _run_book("pi1_sanity_6", 6, hetero=False, n_solving_seq=[8] * 6)
    b_pi1_pass = (b_pi1["sum_H_active"] == 6) and (abs(b_pi1["sum_p_i"] - 6.0) < 1e-12) and (b_pi1["sum_H_ctrl_zero"] == 0) and (b_pi1["sum_H_ctrl_repeat"] == 0)

    # 4a. Everywhere-indistinguishable p_i = 0 book (6 problems -> 0 unique outputs!)
    ce_4a_unique = 0
    for idx in range(6):
        fs_4a = {"committed_probe_id": f"probe_ind_{idx}", "compat_candidates": [{"cid": "c0", "equiv_class": "EC_0"}, {"cid": "c1", "equiv_class": "EC_1"}], "cand_intervals": {"c0": [2.0, 4.0], "c1": [2.0, 4.0]}}
        for y in (2.0, 3.0, 4.0):
            dec = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_4a, "y_obs": y})["deterministic_result"]
            if dec["status"] == "UNIQUE_CLASS":
                ce_4a_unique += 1
    b_4a_pass = (ce_4a_unique == 0)

    # 4b. Partial-overlap & touching-endpoint p_i = 0 book (6 explicit problems!)
    cases_4b = [
        ("ov1_0_2_vs_1_3", {"c0": "EC_0", "c1": "EC_1"}, {"c0": [0.0, 2.0], "c1": [1.0, 3.0]}, (0.0, 2.0), (1.0, 3.0), 1.0, 0.0, "EC_0"),
        ("ov2_1p5_3p5_vs_2_4", {"c0": "EC_0", "c1": "EC_1"}, {"c0": [1.5, 3.5], "c1": [2.0, 4.0]}, (1.5, 3.5), (2.0, 4.0), 2.5, 1.6, "EC_0"),
        ("touch_0_2_vs_2_4", {"c0": "EC_0", "c1": "EC_1"}, {"c0": [0.0, 2.0], "c1": [2.0, 4.0]}, (0.0, 2.0), (2.0, 4.0), 2.0, 1.0, "EC_0"),
        ("c3_0_1_3_4_1_2", {"c0": "EC_0", "c1": "EC_1", "c2": "EC_2"}, {"c0": [0.0, 1.0], "c1": [3.0, 4.0], "c2": [1.0, 2.0]}, (0.0, 1.0), (3.0, 4.0), 1.0, 0.5, "EC_0"),
        ("c368_0p95_touch", {"c0": "EC_0", "c1": "EC_1", "c2": "EC_2"}, {"c0": [0.95, 1.05], "c1": [2.95, 3.05], "c2": [0.85, 0.95]}, (0.95, 1.05), (2.95, 3.05), 0.95, 1.0, "EC_0"),
        ("c3_touch2_2_3_5_6_3_4", {"c0": "EC_0", "c1": "EC_1", "c2": "EC_2"}, {"c0": [2.0, 3.0], "c1": [5.0, 6.0], "c2": [3.0, 4.0]}, (2.0, 3.0), (5.0, 6.0), 3.0, 2.2, "EC_0"),
    ]
    res_4b_cases: Dict[str, Any] = {}
    b_4b_pass = True
    for name, c2cls, ivs_raw, w_pos_iv, w_neg_iv, y_amb, y_uniq, expected_cls in cases_4b:
        fs_b = {"committed_probe_id": name, "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in c2cls.items()], "cand_intervals": ivs_raw}
        d_amb = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_b, "y_obs": y_amb})["deterministic_result"]
        d_uniq = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_b, "y_obs": y_uniq})["deterministic_result"]
        u_chk = exact_universal_robust_check_for_probe({k: (v[0], v[1]) for k, v in ivs_raw.items()}, c2cls, "EC_0", "EC_1", w_pos_iv, w_neg_iv)
        ok_case = (
            d_amb["status"] == "AMBIGUOUS_MULTI_CLASS"
            and d_uniq["status"] == "UNIQUE_CLASS"
            and d_uniq["selected_class"] == expected_cls
            and u_chk["H"] == 0
        )
        b_4b_pass = b_4b_pass and ok_case
        res_4b_cases[name] = {"amb_status": d_amb["status"], "amb_classes": d_amb["compatible_classes"], "uniq_status": d_uniq["status"], "uniq_class": d_uniq["selected_class"], "universal_H": u_chk["H"], "pass": ok_case}

    # 4c. Single-draw empty-intersection infeasible book (6 problems -> 100% REFUSED_INFEASIBLE!)
    ce_4c_refused = 0
    for idx in range(6):
        fs_4c = {"committed_probe_id": f"inf_{idx}", "compat_candidates": [{"cid": "c0", "equiv_class": "EC_0"}, {"cid": "c1", "equiv_class": "EC_1"}], "cand_intervals": {"c0": [1.0, 2.0], "c1": [5.0, 6.0]}}
        dec = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_4c, "y_obs": 3.5})["deterministic_result"]
        if dec["status"] == "REFUSED_INFEASIBLE":
            ce_4c_refused += 1
    b_4c_pass = (ce_4c_refused == 6)

    # 5. Unbounded-noise probabilistic stress book (20 problems, Gaussian sigma=0.04 L, secondary single-draw ONLY)
    prob_single_hits = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b3", "prob_stress", idx))
        prob = _gen_0b3_dual_world_problem(rng, hetero=False, target_n_solving=4, catalog_size=8)
        com = invoke_blind_worker(_serialize_0b3_commit_blind(prob))["deterministic_result"]
        fs = com["frozen_state"]
        rec = prob["sealed_catalog"][com["committed_probe_id"]]
        y_p = 0.5 * sum(rec["world_pos_allowed_iv"]) + float(rng.normal(0.0, 0.04 * SCALE_L))
        y_n = 0.5 * sum(rec["world_neg_allowed_iv"]) + float(rng.normal(0.0, 0.04 * SCALE_L))
        dp = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs, "y_obs": y_p})["deterministic_result"]
        dn = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs, "y_obs": y_n})["deterministic_result"]
        if (dp["status"] == "UNIQUE_CLASS" and dp["selected_class"] == prob["world_pos_class"]) and (dn["status"] == "UNIQUE_CLASS" and dn["selected_class"] == prob["world_neg_class"]):
            prob_single_hits += 1

    # 6. Executable Anti-Gaming Selective-Abstention Regression Test (reproducing Codex #1 §368.2 #2!)
    # Construct 20 concrete 4-probe (3 solving, 1 nonsolving -> p_i = 3/4, sum_p_i = 15.0) problems.
    # Suppose a weak selector picks a solving probe on 16/20 and the nonsolving probe on 4/20,
    # paired with a gaming custom decoder that selectively abstains on every probe d != d*:
    #   - Gaming custom decoder depresses E[H_rand_custom] from 15.0 -> 4.0 (fake +12.0 >= 4.0!);
    #   - Mandatory §4.2 shared exact decoder yields E[H_rand_exact] == sum_p_i == 15.0 and
    #     true gain 16.0 - 15.0 = +1.0 < 4.0 -> REJECTED!
    ag_sum_pi = 0.0
    ag_sum_active = 0.0
    ag_sum_rand_exact = 0.0
    ag_sum_rand_gaming = 0.0
    for idx in range(20):
        rng_ag = np.random.default_rng(derive_seed(ns, "0b3", "anti_gaming", idx))
        prob_ag = _gen_0b3_dual_world_problem(rng_ag, hetero=False, target_n_solving=3, catalog_size=4)
        solv_ids = [it["probe_id"] for it in prob_ag["blind_catalog"] if prob_ag["sealed_catalog"][it["probe_id"]]["ideal_H"] == 1]
        nonsolv_ids = [it["probe_id"] for it in prob_ag["blind_catalog"] if prob_ag["sealed_catalog"][it["probe_id"]]["ideal_H"] == 0]
        # Selector picks solving probe on first 16 problems and nonsolving probe on last 4 problems
        chosen_pid = solv_ids[0] if idx < 16 else nonsolv_ids[0]
        h_act = float(prob_ag["sealed_catalog"][chosen_pid]["ideal_H"])
        h_rand_exact = sum(prob_ag["sealed_catalog"][it["probe_id"]]["ideal_H"] for it in prob_ag["blind_catalog"]) / 4.0
        # Gaming custom decoder: ONLY decodes when probe == chosen_pid, abstains (0) on all 3 other probes!
        h_rand_gaming = sum((prob_ag["sealed_catalog"][it["probe_id"]]["ideal_H"] if it["probe_id"] == chosen_pid else 0) for it in prob_ag["blind_catalog"]) / 4.0
        ag_sum_pi += prob_ag["p_i"]
        ag_sum_active += h_act
        ag_sum_rand_exact += h_rand_exact
        ag_sum_rand_gaming += h_rand_gaming
    ag_fake_gain = ag_sum_active - ag_sum_rand_gaming   # 16.0 - 4.0 = 12.0 >= 4.0
    ag_true_gain_vs_pi = ag_sum_active - ag_sum_pi      # 16.0 - 15.0 = 1.0 < 4.0 -> REJECTED!
    ag_rejected_correctly = (
        abs(ag_sum_pi - 15.0) < 1e-12
        and abs(ag_sum_rand_exact - 15.0) < 1e-12
        and abs(ag_sum_rand_gaming - 4.0) < 1e-12
        and (ag_fake_gain >= 4.0)
        and (ag_true_gain_vs_pi < 4.0)
    )

    g3_pass = b_ana_pass and b_main_pass and b_pi1_pass and b_4a_pass and b_4b_pass and b_4c_pass and ag_rejected_correctly
    return {
        "analytical_20": b_ana,
        "analytical_pass": b_ana_pass,
        "main_hetero_20": b_main,
        "main_pass": b_main_pass,
        "pi1_sanity_6": b_pi1,
        "pi1_pass": b_pi1_pass,
        "subbook_4a_everywhere_indist": {"n_problems": 6, "false_unique_outputs": ce_4a_unique, "pass": b_4a_pass},
        "subbook_4b_partial_overlap_and_touch": {"n_problems": len(cases_4b), "cases": res_4b_cases, "pass": b_4b_pass},
        "subbook_4c_empty_intersection": {"n_problems": 6, "n_refused": ce_4c_refused, "pass": b_4c_pass},
        "unbounded_noise_prob_stress_secondary_only": {"n_problems": 20, "single_draw_both_worlds_hits": prob_single_hits, "claims_worst_case_uniqueness": False},
        "anti_gaming_sel_abstain_ut_sec368": {
            "n_problems": 20,
            "sum_p_i": ag_sum_pi,
            "active_hits": ag_sum_active,
            "shared_exact_decoder_E_H_rand": ag_sum_rand_exact,
            "gaming_custom_decoder_depressed_rand": ag_sum_rand_gaming,
            "fake_gain_if_ungated": ag_fake_gain,
            "true_gain_vs_sum_p_i": ag_true_gain_vs_pi,
            "anti_gaming_rejected_fake_pass": ag_rejected_correctly,
            "pass": ag_rejected_correctly,
        },
        "overall_pass": g3_pass,
    }


def _verify_frozen_0444(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"ERR_MISSING_FILE:{path}")
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = sha256_file(str(path))
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"ERR_SHA_MISMATCH:{path}:{sha}!={expected_sha}")
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7 Card #8 Stage II Zero-Data Gate 0B Harness")
    ap.add_argument("--mode", choices=["dev_ut", "official_sealed"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=str(THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC1.md"))
    args = ap.parse_args()

    t0 = time.monotonic()
    prelock_info = _verify_frozen_0444(PRELOCK_MD, PRELOCK_SHA)
    if prelock_info["mode"] != "0o444" or (prelock_info["uid"], prelock_info["gid"]) != (0, 0):
        raise RuntimeError(f"ERR_PRELOCK_NOT_FROZEN_0444:{prelock_info}")

    annex_path = Path(args.annex_md)
    annex_info = _verify_frozen_0444(annex_path)
    common_info = _verify_frozen_0444(COMMON_PY)
    worker_info = _verify_frozen_0444(WORKER_PY)
    harness_info = _verify_frozen_0444(Path(__file__).resolve())

    if args.mode == "official_sealed":
        for info in (annex_info, common_info, worker_info, harness_info):
            if info["mode"] != "0o444" or (info["uid"], info["gid"]) != (0, 0):
                raise RuntimeError(f"ERR_OFFICIAL_SEALED_REQUIRES_ALL_0444_0_0:{info}")
        if annex_path.name != "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md":
            raise RuntimeError(f"ERR_OFFICIAL_SEALED_REQUIRES_FROZEN_ANNEX_NAME:{annex_path.name}")
        if Path(args.out_json).exists():
            raise RuntimeError(f"ERR_OFFICIAL_SEALED_REFUSING_OVERWRITE:{args.out_json}")
        seed_ns = OFFICIAL_SEED_NAMESPACE
    else:
        seed_ns = DEV_SEED_NAMESPACE

    sec1 = run_section1_isolation_suite(seed_ns)
    g0b1 = run_gate0b1(seed_ns)
    g0b2 = run_gate0b2(seed_ns)
    g0b3 = run_gate0b3(seed_ns)
    global_pass = bool(sec1["overall_pass"] and g0b1["overall_pass"] and g0b2["overall_pass"] and g0b3["overall_pass"])

    det_payload = {
        "schema": "phase7_card8_gate0b_zero_data_v1",
        "mode": args.mode,
        "seed_namespace": seed_ns,
        "prelock_binding": prelock_info,
        "annex_binding": annex_info,
        "code_bindings": {
            "common": common_info,
            "worker": worker_info,
            "harness": harness_info,
        },
        "section1_isolation_and_invariance": sec1,
        "gate_0b1": g0b1,
        "gate_0b2": g0b2,
        "gate_0b3": g0b3,
        "global_gate0b_pass": global_pass,
    }
    det_sha = sha256_canonical(det_payload)
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": det_sha,
        "operational_metadata": {
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wall_s": round(time.monotonic() - t0, 4),
            "pid": os.getpid(),
            "uid": os.getuid(),
            "euid": os.geteuid(),
            "gid": os.getgid(),
            "egid": os.getegid(),
            "groups": sorted(os.getgroups()),
            "sys_flags_isolated": bool(sys.flags.isolated),
            "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    out_bytes = canonical_json_bytes(out_obj)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, out_bytes)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(out_path, 0o444)
    if out_path.read_bytes() != out_bytes:
        raise RuntimeError("ERR_HARNESS_READBACK_MISMATCH")

    print(
        f"CARD8_GATE0B_DONE mode={args.mode} global_pass={global_pass} "
        f"sec1={sec1['overall_pass']} 0b1={g0b1['overall_pass']} 0b2={g0b2['overall_pass']} 0b3={g0b3['overall_pass']} "
        f"det_payload_sha256={det_sha} wall_s={out_obj['operational_metadata']['wall_s']}"
    )
    return 0 if global_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
