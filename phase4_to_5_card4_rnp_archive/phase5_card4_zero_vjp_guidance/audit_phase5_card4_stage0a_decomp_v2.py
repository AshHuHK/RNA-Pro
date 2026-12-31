#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-0 Module 0A v2:
Non-Tautological Error Decomposition Synthetic Audit & Strictly Non-Pooled Historical Reconciliation.

Governing Pre-Locks (Errata v1.2 > Addendum v1.1 > Pre-Lock v1 on any conflict):
- PHASE5_CARD4_STAGE0_PRELOCK_v1.md (b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39)
- PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md (32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0)
- PHASE5_CARD4_STAGE0_PRELOCK_ERRATA_v1.2.md (4c759fa127bd2fa57433e82ebc7a3c8b80f2bea6c076f5e917c7a0d7de38102e)

Strict Boundaries:
- Runs ONLY as UID/GID 65534 (nobody), CUDA_VISIBLE_DEVICES='', network hard-blocked.
- Single byte-stream SHA-256 verification of the exact 7 whitelisted files BEFORE any parsing.
- NEVER modifies permissions on any existing file.
- NEVER opens an 8th file, NEVER follows embedded paths, NEVER reads Stage-1C Layer-2, refs_asm1, 4cd5ed2c, or late.
- NEVER decodes Stage-1C Layer-2 from disclosed closure text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import stat
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C4_DIR = ROOT / "RFM_rnp_exec" / "phase5_card4_zero_vjp_guidance"

PRELOCK_V1_SHA = "b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39"
ADDENDUM_V11_SHA = "32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0"
ERRATA_V12_SHA = "4c759fa127bd2fa57433e82ebc7a3c8b80f2bea6c076f5e917c7a0d7de38102e"

WHITELIST_0A: Dict[str, Dict[str, Any]] = {
    "c3_stage1c_layer1": {
        "path": ROOT / "RFM_rnp_exec/phase5_card3_native_constraint/stage1c_9N9C_u_eval_parent_v1/stage1c_9N9C_u_ref_diag_v1/stage1c_layer1_opaque_report.json",
        "sha256": "abf75bf2500fa1beae649145dc65b7ae62d98e1ebf3da957c2916b562f0c13c2",
        "size": 10386796,
        "expected_mode": "0o444",
        "kind": "json",
    },
    "c1_eval_report": {
        "path": ROOT / "RFM_rnp_exec/phase5_rnamsa_and_local/card1_run/phase5_card1_eval_report.json",
        "sha256": "e4fcc96c05045e3ec1b09bc974527b02ac7ea7b8320ee00ae3338cb6b94b5de8",
        "size": 1542408,
        "expected_mode": "0o644",
        "kind": "json",
    },
    "p4c_9zif_report": {
        "path": ROOT / "RFM_rnp_exec/phase4_pan_rnp_audit/cond4c_9zif_run/cond4c_eval_report.json",
        "sha256": "0381f2314c2014561c5851f017b96c8fb336e3842a069226c65b65e52605140d",
        "size": 45085,
        "expected_mode": "0o644",
        "kind": "json",
    },
    "p4b_v11_report": {
        "path": ROOT / "RFM_rnp_exec/phase4_pan_rnp_audit/phase4b_pan_rnp_report_v1.1.json",
        "sha256": "bf1156664becc214f2454f19793828b4130d520e83abcda0d5285dab6d9a57de",
        "size": 195332,
        "expected_mode": "0o644",
        "kind": "json",
    },
    "c1_errata_md": {
        "path": ROOT / "RFM_rnp_exec/phase5_rnamsa_and_local/card1_run/PHASE5_CARD1_ERRATA_v1.1.md",
        "sha256": "ce139263eef2fe2167c100cc04e4cde3b36bded80add2b98bf8ea48f851c3213",
        "size": 7934,
        "expected_mode": "0o644",
        "kind": "md_digest_only",
    },
    "c3_stage1c_closure_md": {
        "path": ROOT / "RFM_rnp_exec/phase5_card3_native_constraint/PHASE5_CARD3_STAGE1C_CLOSURE_REPORT_v1.md",
        "sha256": "9ebcdde23518b14eff757101d38e12d3651642f85672b74e82cc17b208a4d7f1",
        "size": 23290,
        "expected_mode": "0o444",
        "kind": "md_digest_only",
    },
    "c3_closure_note160_md": {
        "path": ROOT / "RFM_discuss/work_codex1/p5_c3_closure_note160.md",
        "sha256": "4786b9826c270784ab141849395e84c6226957898634b724e2164b3fee8bec76",
        "size": 1706,
        "expected_mode": "0o444",
        "kind": "md_digest_only",
    },
}


def _block_network() -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE0A_V2")
    socket.socket = _deny  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"STAGE0A_V2_ASSERTION_FAILED: {msg}")


def _read_single_stream_verified(path: Path, expected_sha: str, expected_size: int, expected_mode: str) -> Tuple[bytes, Dict[str, Any]]:
    st_l = os.lstat(path)
    _require(stat.S_ISREG(st_l.st_mode), f"Not a regular file: {path}")
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st_f = os.fstat(fd)
        _require((st_l.st_dev, st_l.st_ino) == (st_f.st_dev, st_f.st_ino), f"Path race on {path}")
        chunks: List[bytes] = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
        raw = b"".join(chunks)
        st_after = os.fstat(fd)
        _require(st_f.st_mtime_ns == st_after.st_mtime_ns and st_f.st_size == st_after.st_size, f"Mid-read mutation on {path}")
    finally:
        os.close(fd)
    got_sha = hashlib.sha256(raw).hexdigest()
    got_mode = oct(stat.S_IMODE(st_f.st_mode))
    _require(len(raw) == expected_size, f"Size mismatch on {path}: got {len(raw)} != {expected_size}")
    _require(got_sha == expected_sha, f"SHA mismatch on {path}: got {got_sha} != {expected_sha}")
    _require(got_mode == expected_mode, f"Mode mismatch on {path}: got {got_mode} != {expected_mode}")
    return raw, {
        "path": str(path),
        "mode": got_mode,
        "uid": int(st_f.st_uid),
        "gid": int(st_f.st_gid),
        "size_bytes": len(raw),
        "sha256": got_sha,
        "single_stream_verified": True,
    }


# =============================================================================
# Part 0A-1: Non-Tautological Proper SO(3) Kabsch & Algebraic Decompositions
# =============================================================================

def proper_kabsch_so3(X: np.ndarray, Y: np.ndarray, rank_tol: float = 1e-10) -> Dict[str, Any]:
    """Proper SO(3) Kabsch aligning X -> Y (both shape [N, 3], float64).
    Tracks BOTH:
      - rank_based_non_unique (cov_rank <= 1 or point rank <= 1), AND
      - reflected_sigma2_eq_sigma3_non_unique (det(H) < 0 and |sigma_2 - sigma_3| <= rank_tol * max(sigma_1, 1)).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    _require(X.ndim == 2 and Y.ndim == 2 and X.shape == Y.shape and X.shape[1] == 3, "Shape mismatch")
    n = X.shape[0]
    if n == 0:
        return {"defined": False, "reason": "empty_common_points"}
    xc = X - X.mean(axis=0, keepdims=True)
    yc = Y - Y.mean(axis=0, keepdims=True)
    H = xc.T @ yc  # 3x3
    det_H = float(np.linalg.det(H))
    U, S, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    det_R = float(np.linalg.det(R))
    _require(abs(det_R - 1.0) <= 1e-12, f"Non-proper rotation det={det_R}")
    t = Y.mean(axis=0) - (X.mean(axis=0) @ R.T)
    X_aligned = (X @ R.T) + t
    mse = float(np.mean(np.sum((X_aligned - Y) ** 2, axis=1)))
    svd_mse = float((np.sum(xc ** 2) + np.sum(yc ** 2) - 2.0 * (S[0] + S[1] + d * S[2])) / n)
    svd_err = float(abs(mse - svd_mse))

    s_scale = max(float(S[0]), 1.0)
    cov_rank = int(np.sum(S > rank_tol * s_scale))
    sx = np.linalg.svd(xc, compute_uv=False)
    sy = np.linalg.svd(yc, compute_uv=False)
    pt_rank_x = int(np.sum(sx > rank_tol * max(float(sx[0]) if sx.size else 1.0, 1.0)))
    pt_rank_y = int(np.sum(sy > rank_tol * max(float(sy[0]) if sy.size else 1.0, 1.0)))

    rank_non_unique = bool(cov_rank <= 1 or min(pt_rank_x, pt_rank_y) <= 1)
    # Full-rank reflection with sigma_2 == sigma_3 admits a continuous S^1 (or S^2 if sigma_1==sigma_2==sigma_3) family of optimal SO(3) rotations!
    refl_deg_non_unique = bool(cov_rank == 3 and det_H < -rank_tol and abs(float(S[1]) - float(S[2])) <= rank_tol * s_scale)
    cont_non_unique = bool(rank_non_unique or refl_deg_non_unique)
    return {
        "defined": True,
        "n_points": int(n),
        "R": R,
        "t": t,
        "det_R": det_R,
        "det_H": det_H,
        "mse": mse,
        "svd_mse": svd_mse,
        "svd_mse_abs_err": svd_err,
        "singular_values_H": [float(v) for v in S],
        "cov_rank": cov_rank,
        "pt_rank_x": pt_rank_x,
        "pt_rank_y": pt_rank_y,
        "rank_based_non_unique": rank_non_unique,
        "reflected_sigma2_eq_sigma3_non_unique": refl_deg_non_unique,
        "continuous_rotation_non_unique": cont_non_unique,
    }


def frame_rna_decomposition(
    P_pred: np.ndarray,
    P_nat: np.ndarray,
    R_pred: np.ndarray,
    R_nat: np.ndarray,
    mask_p: Optional[np.ndarray] = None,
    mask_r: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    P_pred = np.asarray(P_pred, dtype=np.float64)
    P_nat = np.asarray(P_nat, dtype=np.float64)
    R_pred = np.asarray(R_pred, dtype=np.float64)
    R_nat = np.asarray(R_nat, dtype=np.float64)
    if mask_p is not None:
        mp = np.asarray(mask_p, dtype=bool)
        P_pred, P_nat = P_pred[mp], P_nat[mp]
    if mask_r is not None:
        mr = np.asarray(mask_r, dtype=bool)
        R_pred, R_nat = R_pred[mr], R_nat[mr]
    if P_pred.shape[0] == 0 or R_pred.shape[0] == 0:
        return {"defined": False, "reason": "empty_common_points"}

    pfit = proper_kabsch_so3(P_pred, P_nat)
    rfit = proper_kabsch_so3(R_pred, R_nat)
    Rp, tp = pfit["R"], pfit["t"]

    R_in_p = (R_pred @ Rp.T) + tp
    F2 = float(np.mean(np.sum((R_in_p - R_nat) ** 2, axis=1)))
    com_err_vec = R_in_p.mean(axis=0) - R_nat.mean(axis=0)
    T2 = float(np.sum(com_err_vec ** 2))
    R_pred_c = R_pred - R_pred.mean(axis=0, keepdims=True)
    R_nat_c = R_nat - R_nat.mean(axis=0, keepdims=True)
    centered_mse_prot_rot = float(np.mean(np.sum((R_pred_c @ Rp.T - R_nat_c) ** 2, axis=1)))
    I2 = float(rfit["mse"])
    G_indep = float(centered_mse_prot_rot - I2)
    pyth_resid = float(abs(F2 - (T2 + centered_mse_prot_rot)))
    full_resid = float(abs(F2 - (T2 + I2 + G_indep)))
    return {
        "defined": True,
        "n_prot": int(P_pred.shape[0]),
        "n_rna": int(R_pred.shape[0]),
        "F2": F2,
        "T2": T2,
        "I2": I2,
        "I2_svd": float(rfit["svd_mse"]),
        "I2_svd_abs_err": float(rfit["svd_mse_abs_err"]),
        "prot_svd_abs_err": float(pfit["svd_mse_abs_err"]),
        "centered_mse_prot_rot": centered_mse_prot_rot,
        "G_indep": G_indep,
        "pyth_resid": pyth_resid,
        "full_identity_resid": full_resid,
        "G_nonneg": bool(G_indep >= -1e-12),
        "prot_cov_rank": pfit["cov_rank"],
        "prot_continuous_rotation_non_unique": pfit["continuous_rotation_non_unique"],
        "rna_cov_rank": rfit["cov_rank"],
        "rna_continuous_rotation_non_unique": rfit["continuous_rotation_non_unique"],
    }


def homodimer_exact_decomposition(
    X_chains: List[np.ndarray],
    Y_chains: List[np.ndarray],
    masks: Optional[List[np.ndarray]] = None,
) -> Dict[str, Any]:
    _require(len(X_chains) == len(Y_chains) and len(X_chains) >= 1, "Chain list mismatch")
    xs, ys = [], []
    for i, (xc, yc) in enumerate(zip(X_chains, Y_chains)):
        xc = np.asarray(xc, dtype=np.float64)
        yc = np.asarray(yc, dtype=np.float64)
        if masks is not None:
            m = np.asarray(masks[i], dtype=bool)
            xc, yc = xc[m], yc[m]
        if xc.shape[0] > 0:
            xs.append(xc)
            ys.append(yc)
    if not xs:
        return {"defined": False, "reason": "empty_common_points"}
    X_all = np.concatenate(xs, axis=0)
    Y_all = np.concatenate(ys, axis=0)
    gfit = proper_kabsch_so3(X_all, Y_all)
    Q, t = gfit["R"], gfit["t"]
    D_dimer2 = float(gfit["mse"])

    n_tot = int(X_all.shape[0])
    w_indep = 0.0
    w_shared = 0.0
    per_chain_detail = []
    for j, (xj, yj) in enumerate(zip(xs, ys)):
        nj = int(xj.shape[0])
        cfit = proper_kabsch_so3(xj, yj)
        Qj = cfit["R"]
        dj2 = float(cfit["mse"])
        xbar = xj.mean(axis=0)
        ybar = yj.mean(axis=0)
        xc = xj - xbar
        yc = yj - ybar
        com_term = float(np.sum(((xbar @ Q.T) + t - ybar) ** 2))
        rot_cross_term = float(2.0 * np.mean(np.sum(yc * (xc @ (Qj - Q).T), axis=1)))
        Cj = com_term + rot_cross_term
        w_indep += nj * dj2
        w_shared += nj * Cj
        per_chain_detail.append({
            "chain_idx": j,
            "n_matched": nj,
            "d_j2": dj2,
            "d_j2_svd_err": float(cfit["svd_mse_abs_err"]),
            "com_term": com_term,
            "rot_cross_term": rot_cross_term,
            "C_j": Cj,
            "cov_rank": cfit["cov_rank"],
            "continuous_rotation_non_unique": cfit["continuous_rotation_non_unique"],
        })
    D_indep2 = float(w_indep / n_tot)
    D_shared2 = float(w_shared / n_tot)
    resid = float(abs(D_dimer2 - (D_indep2 + D_shared2)))
    return {
        "defined": True,
        "n_total": n_tot,
        "D_dimer2": D_dimer2,
        "D_dimer2_svd_err": float(gfit["svd_mse_abs_err"]),
        "D_indep2": D_indep2,
        "D_shared2_indep_formula": D_shared2,
        "identity_abs_resid": resid,
        "D_shared2_nonneg": bool(D_shared2 >= -1e-12),
        "per_chain": per_chain_detail,
    }


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_axis_angle(axis: np.ndarray, theta: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _rot_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _assert_frame_gate(f: Dict[str, Any], tol: float, label: str) -> None:
    _require(f["defined"], f"{label}: undefined")
    _require(f["pyth_resid"] <= tol, f"{label}: pyth_resid={f['pyth_resid']} > {tol}")
    _require(f["full_identity_resid"] <= tol, f"{label}: full_identity_resid={f['full_identity_resid']} > {tol}")
    _require(f["I2_svd_abs_err"] <= tol, f"{label}: I2_svd_abs_err={f['I2_svd_abs_err']} > {tol}")
    _require(f["prot_svd_abs_err"] <= tol, f"{label}: prot_svd_abs_err={f['prot_svd_abs_err']} > {tol}")
    _require(f["G_nonneg"], f"{label}: G_nonneg is False")


def _assert_homodimer_gate(h: Dict[str, Any], tol: float, label: str) -> None:
    _require(h["defined"], f"{label}: undefined")
    _require(h["identity_abs_resid"] <= tol, f"{label}: identity_abs_resid={h['identity_abs_resid']} > {tol}")
    _require(h["D_dimer2_svd_err"] <= tol, f"{label}: D_dimer2_svd_err={h['D_dimer2_svd_err']} > {tol}")
    _require(h["D_shared2_nonneg"], f"{label}: D_shared2_nonneg is False")
    for ch in h["per_chain"]:
        _require(ch["d_j2_svd_err"] <= tol, f"{label}: chain {ch['chain_idx']} d_j2_svd_err={ch['d_j2_svd_err']} > {tol}")


def run_synthetic_0a_suite() -> Dict[str, Any]:
    tol = 1e-12
    rng = np.random.default_rng(20261229)
    P_nat = rng.normal(scale=5.0, size=(24, 3))
    R_nat = rng.normal(scale=4.0, size=(16, 3)) + np.array([15.0, -3.0, 2.0])

    out: Dict[str, Any] = {"fp64_strict_tol": tol, "n_fixtures": 12, "fixtures": {}}

    # 1. Pure rigid translation
    shift = np.array([3.0, -4.0, 12.0])
    f1 = frame_rna_decomposition(P_nat, P_nat, R_nat + shift, R_nat)
    _assert_frame_gate(f1, tol, "F1")
    _require(abs(f1["T2"] - 169.0) <= tol and f1["I2"] <= tol and abs(f1["G_indep"]) <= tol, "F1 values fail")
    out["fixtures"]["01_pure_rigid_translation"] = f1

    # 2. Pure rigid proper rotation
    Rc = R_nat - R_nat.mean(axis=0, keepdims=True)
    R_rot = (Rc @ _rot_xyz(0.5, -0.8, 1.1).T) + R_nat.mean(axis=0, keepdims=True)
    f2 = frame_rna_decomposition(P_nat, P_nat, R_rot, R_nat)
    _assert_frame_gate(f2, tol, "F2")
    _require(f2["T2"] <= tol and f2["I2"] <= tol and f2["G_indep"] > 1.0, "F2 values fail")
    out["fixtures"]["02_pure_rigid_rotation"] = f2

    # 3. Pure internal shear deformation (G couples conformation and rotation)
    deform = np.zeros_like(R_nat)
    deform[:, 0] = 0.6 * Rc[:, 1]
    deform -= deform.mean(axis=0, keepdims=True)
    f3 = frame_rna_decomposition(P_nat, P_nat, R_nat + deform, R_nat)
    _assert_frame_gate(f3, tol, "F3")
    _require(f3["T2"] <= tol and f3["I2"] > 0.0 and f3["G_indep"] > 0.0, "F3 values fail")
    f3["note"] = "Pure non-rigid shear produces G_indep > 0 even when protein frame is exact, proving G couples conformation and rotation (NOT a pure rigid angle)."
    out["fixtures"]["03_pure_internal_deformation_G_coupling"] = f3

    # 4. 6-point fixed-90deg rotation scale test (pred-only 2x -> 8/3, both 2x -> 16/3)
    oct6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    oct6_rot90 = oct6 @ _rot_z(math.pi / 2.0).T
    f4_base = frame_rna_decomposition(P_nat, P_nat, oct6_rot90, oct6)
    f4_pred2 = frame_rna_decomposition(P_nat, P_nat, 2.0 * oct6_rot90, oct6)
    f4_both2 = frame_rna_decomposition(P_nat, P_nat, 2.0 * oct6_rot90, 2.0 * oct6)
    for lbl, fx in (("F4_base", f4_base), ("F4_pred2", f4_pred2), ("F4_both2", f4_both2)):
        _assert_frame_gate(fx, tol, lbl)
    err4 = max(
        abs(f4_base["G_indep"] - 4.0 / 3.0),
        abs(f4_pred2["G_indep"] - 8.0 / 3.0),
        abs(f4_both2["G_indep"] - 16.0 / 3.0),
    )
    _require(err4 <= tol, f"F4 scale err={err4}")
    out["fixtures"]["04_6pt_rot90_scale_pred_vs_both"] = {
        "scale_1_1_G": f4_base["G_indep"],
        "expected_1_1_G": 4.0 / 3.0,
        "scale_pred2_nat1_G": f4_pred2["G_indep"],
        "expected_pred2_nat1_G": 8.0 / 3.0,
        "scale_pred2_nat2_G": f4_both2["G_indep"],
        "expected_pred2_nat2_G": 16.0 / 3.0,
        "max_abs_err": err4,
        "all_identity_and_svd_resids_le_1e12": True,
    }

    # 5. Combined translation + rotation + deformation + protein perturbation
    P_pred5 = (P_nat @ _rot_xyz(0.2, 0.3, -0.4).T) + np.array([-5.0, 2.0, 1.0]) + rng.normal(scale=0.3, size=P_nat.shape)
    R_pred5 = (R_nat @ _rot_xyz(-0.3, 0.7, 0.2).T) + np.array([2.0, 6.0, -3.0]) + rng.normal(scale=0.8, size=R_nat.shape)
    f5 = frame_rna_decomposition(P_pred5, P_nat, R_pred5, R_nat)
    _assert_frame_gate(f5, tol, "F5")
    _require(f5["T2"] > 0 and f5["I2"] > 0 and f5["G_indep"] > 0, "F5 values fail")
    out["fixtures"]["05_combined_perturbation"] = f5

    # 6. Full-rank non-degenerate mirror reflection (strictly unique optimal proper SO(3), strictly positive I^2)
    tetra_full = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 2.5, 0.0], [0.7, 0.8, 3.0], [-1.0, 1.2, -1.5]], dtype=np.float64)
    tetra_mir = tetra_full.copy()
    tetra_mir[:, 2] *= -1.0
    f6 = proper_kabsch_so3(tetra_mir, tetra_full)
    _require(
        f6["defined"] and f6["cov_rank"] == 3 and f6["det_H"] < 0.0
        and not f6["continuous_rotation_non_unique"]
        and f6["mse"] > 1.0 and f6["svd_mse_abs_err"] <= tol,
        "F6 fail",
    )
    out["fixtures"]["06_mirror_reflection_fullrank_nondegenerate_proper_so3"] = {
        "cov_rank": f6["cov_rank"],
        "det_H": f6["det_H"],
        "det_R": f6["det_R"],
        "singular_values_H": f6["singular_values_H"],
        "continuous_rotation_non_unique": f6["continuous_rotation_non_unique"],
        "proper_so3_I2_mse": f6["mse"],
        "svd_mse_abs_err": f6["svd_mse_abs_err"],
        "strictly_positive_I2": True,
    }

    # 7. Rank-2 non-collinear planar (unique SO(3)) vs Rank-1 collinear (continuous non-unique)
    planar_nat = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [-1.5, 1.0, 0.0]], dtype=np.float64)
    R_true_p = _rot_xyz(0.4, -0.6, 0.9)
    planar_pred = planar_nat @ R_true_p.T + np.array([3.0, -2.0, 5.0])
    f7a = proper_kabsch_so3(planar_pred, planar_nat)
    rot_rec_err = float(np.max(np.abs(f7a["R"] - R_true_p.T)))
    _require(
        f7a["cov_rank"] == 2 and not f7a["continuous_rotation_non_unique"]
        and f7a["mse"] <= tol and f7a["svd_mse_abs_err"] <= tol and rot_rec_err <= tol,
        f"F7a planar fail: rot_err={rot_rec_err}, svd_err={f7a['svd_mse_abs_err']}",
    )

    collin_nat = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64)
    collin_pred = collin_nat @ _rot_xyz(0.2, 0.5, 0.7).T
    f7b = proper_kabsch_so3(collin_pred, collin_nat)
    _require(
        f7b["cov_rank"] == 1 and f7b["rank_based_non_unique"] and f7b["continuous_rotation_non_unique"]
        and f7b["mse"] <= tol and f7b["svd_mse_abs_err"] <= tol,
        "F7b collinear fail",
    )
    out["fixtures"]["07_rank2_planar_unique_vs_rank1_collinear_nonunique"] = {
        "rank2_planar": {
            "cov_rank": f7a["cov_rank"],
            "pt_rank_x": f7a["pt_rank_x"],
            "continuous_rotation_non_unique": f7a["continuous_rotation_non_unique"],
            "mse": f7a["mse"],
            "svd_mse_abs_err": f7a["svd_mse_abs_err"],
            "exact_so3_recovery_max_abs_err": rot_rec_err,
        },
        "rank1_collinear": {
            "cov_rank": f7b["cov_rank"],
            "pt_rank_x": f7b["pt_rank_x"],
            "rank_based_non_unique": f7b["rank_based_non_unique"],
            "continuous_rotation_non_unique": f7b["continuous_rotation_non_unique"],
            "mse": f7b["mse"],
            "svd_mse_abs_err": f7b["svd_mse_abs_err"],
        },
    }

    # 8. Homodimer unequal lengths (n_A=7, n_B=13) non-tautological exact decomposition
    A_nat = rng.normal(scale=4.0, size=(7, 3)) + np.array([-8.0, 0.0, 0.0])
    B_nat = rng.normal(scale=4.0, size=(13, 3)) + np.array([8.0, 2.0, -1.0])
    A_pred = (A_nat @ _rot_xyz(0.15, -0.2, 0.1).T) + np.array([0.4, -0.3, 0.2]) + rng.normal(scale=0.4, size=A_nat.shape)
    B_pred = (B_nat @ _rot_xyz(-0.3, 0.4, -0.25).T) + np.array([-1.5, 2.0, -0.8]) + rng.normal(scale=0.6, size=B_nat.shape)
    f8 = homodimer_exact_decomposition([A_pred, B_pred], [A_nat, B_nat])
    _assert_homodimer_gate(f8, tol, "F8")
    _require(f8["D_shared2_indep_formula"] > 0.0, "F8 D_shared2 not positive")
    out["fixtures"]["08_homodimer_unequal_lengths_nontautological"] = f8

    # 9. Missing-point masks + empty common points -> undefined
    mA = np.array([True, False, True, True, True, False, True])
    mB = np.array([True] * 10 + [False] * 3)
    f9 = homodimer_exact_decomposition([A_pred, B_pred], [A_nat, B_nat], masks=[mA, mB])
    _assert_homodimer_gate(f9, tol, "F9")
    _require(f9["n_total"] == 15, "F9 n_total mismatch")
    f9_empty = homodimer_exact_decomposition([A_pred], [A_nat], masks=[np.zeros(7, dtype=bool)])
    f9_rna_empty = frame_rna_decomposition(P_nat, P_nat, R_nat, R_nat, mask_r=np.zeros(16, dtype=bool))
    _require((not f9_empty["defined"]) and (not f9_rna_empty["defined"]), "F9 empty fail")
    out["fixtures"]["09_missing_point_masks_and_empty_undefined"] = {
        "masked_homodimer": f9,
        "empty_homodimer": f9_empty,
        "empty_rna_frame": f9_rna_empty,
    }

    # 10. Identical-chain swap & exact discrete tie (all assertions gated!)
    C_base = rng.normal(scale=3.0, size=(10, 3))
    R180 = _rot_z(math.pi)
    A_sym = C_base + np.array([6.0, 0.0, 0.0])
    B_sym = (C_base @ R180.T) + np.array([-6.0, 0.0, 0.0])
    f10_m0 = homodimer_exact_decomposition([A_sym, B_sym], [A_sym, B_sym])
    f10_m1 = homodimer_exact_decomposition([B_sym, A_sym], [A_sym, B_sym])
    _assert_homodimer_gate(f10_m0, tol, "F10_M0")
    _assert_homodimer_gate(f10_m1, tol, "F10_M1")
    tie_diff = abs(f10_m0["D_dimer2"] - f10_m1["D_dimer2"])
    discrete_tie = bool(tie_diff <= tol)
    _require(discrete_tie, f"F10 tie fail: {tie_diff}")
    out["fixtures"]["10_identical_chain_swap_exact_discrete_tie"] = {
        "M0_D_dimer2": f10_m0["D_dimer2"],
        "M1_D_dimer2": f10_m1["D_dimer2"],
        "discrete_mapping_tie": discrete_tie,
        "tie_abs_diff": tie_diff,
        "M0_identity_resid": f10_m0["identity_abs_resid"],
        "M1_identity_resid": f10_m1["identity_abs_resid"],
        "M0_svd_err": f10_m0["D_dimer2_svd_err"],
        "M1_svd_err": f10_m1["D_dimer2_svd_err"],
    }

    # 11. Global SE(3) invariance & uniform scaling s^2 law (STRICT 1e-12 gate!)
    Rg = _rot_xyz(1.2, -0.7, 0.5)
    tg = np.array([42.0, -17.0, 9.5])
    f11_se3 = frame_rna_decomposition(P_pred5 @ Rg.T + tg, P_nat, R_pred5 @ Rg.T + tg, R_nat)
    _assert_frame_gate(f11_se3, tol, "F11_SE3")
    se3_diffs = {k: abs(f11_se3[k] - f5[k]) for k in ("F2", "T2", "I2", "G_indep")}
    _require(max(se3_diffs.values()) <= tol, f"F11 SE(3) > 1e-12: {se3_diffs}")
    s_fac = 3.0
    f11_sc = frame_rna_decomposition(s_fac * P_pred5, s_fac * P_nat, s_fac * R_pred5, s_fac * R_nat)
    _assert_frame_gate(f11_sc, tol, "F11_SCALE")
    sc_diffs = {k: abs(f11_sc[k] - (s_fac ** 2) * f5[k]) for k in ("F2", "T2", "I2", "G_indep")}
    _require(max(sc_diffs.values()) <= tol, f"F11 scale > 1e-12: {sc_diffs}")
    out["fixtures"]["11_global_se3_invariance_and_s2_scaling"] = {
        "se3_max_abs_diff": max(se3_diffs.values()),
        "se3_diffs": se3_diffs,
        "scale_factor": s_fac,
        "scale_s2_max_abs_diff": max(sc_diffs.values()),
        "scale_s2_diffs": sc_diffs,
        "strict_1e12_gate_pass": True,
    }

    # 12. Full-rank reflected continuous degeneracy (Codex #1 §166.2.3):
    # 6 axis points (+/-1,0,0), (0,+/-1,0), (0,0,+/-1) under global inversion X = -Y (det(H) < 0, S = [2,2,2], sigma_2 == sigma_3)!
    # Any 180-deg proper SO(3) rotation about ANY unit axis u in S^2 maps -u -> -u (error 2u, dist^2=4) and preserves the perpendicular plane!
    # Wait: for u=(0,0,1), R_z(pi) maps (-x,-y,-z) -> (+x,+y,-z), matching +/-x and +/-y exactly and flipping +/-z (dist^2 = 2*4/6 = 4/3)!
    # For ANY unit axis u, R(u, pi) maps -y -> (2 u u^T - I)(-y) = y - 2 (u.y) u, so ||R(-y) - y||^2 = 4 (u.y)^2.
    # Averaged over 6 axis points: mean = (4/6) * 2 * (u_x^2 + u_y^2 + u_z^2) = 4/3 CONSTANT over the entire S^2 continuous manifold of axes u!
    oct6_inv = -oct6
    f12 = proper_kabsch_so3(oct6_inv, oct6)
    _require(
        f12["defined"] and f12["cov_rank"] == 3 and f12["det_H"] < -1.0
        and f12["reflected_sigma2_eq_sigma3_non_unique"] and f12["continuous_rotation_non_unique"]
        and abs(f12["mse"] - 4.0 / 3.0) <= tol and f12["svd_mse_abs_err"] <= tol,
        f"F12 full-rank reflected degeneracy fail: {f12}",
    )
    # Explicitly evaluate 3 distinct continuous axes u1, u2, u3 in SO(3) showing identical minimal MSE = 4/3
    axes_demo = [np.array([1.0, 0.0, 0.0]), np.array([1.0, 2.0, 3.0]), np.array([-0.5, 0.7, 0.4])]
    demo_mses = []
    for ax in axes_demo:
        R_pi = _rot_axis_angle(ax, math.pi)
        _require(abs(float(np.linalg.det(R_pi)) - 1.0) <= tol, "Axis-angle det!=1")
        demo_mses.append(float(np.mean(np.sum((oct6_inv @ R_pi.T - oct6) ** 2, axis=1))))
    _require(max(abs(m - 4.0 / 3.0) for m in demo_mses) <= tol, f"F12 distinct SO(3) axes MSEs={demo_mses}")
    out["fixtures"]["12_fullrank_reflected_octahedron_sigma2_eq_sigma3"] = {
        "cov_rank": f12["cov_rank"],
        "det_H": f12["det_H"],
        "singular_values_H": f12["singular_values_H"],
        "rank_based_non_unique": f12["rank_based_non_unique"],
        "reflected_sigma2_eq_sigma3_non_unique": f12["reflected_sigma2_eq_sigma3_non_unique"],
        "continuous_rotation_non_unique": f12["continuous_rotation_non_unique"],
        "optimal_proper_so3_mse": f12["mse"],
        "svd_mse_abs_err": f12["svd_mse_abs_err"],
        "three_distinct_optimal_so3_axis_mses": demo_mses,
        "max_diff_from_4_over_3": max(abs(m - 4.0 / 3.0) for m in demo_mses),
        "note": "Demonstrates that full-rank det(H)<0 with sigma_2==sigma_3 ALSO yields a continuous family of optimal proper SO(3) rotations (not solely rank<=1).",
    }

    out["all_synthetic_fixtures_pass"] = True
    return out


# =============================================================================
# Part 0A-2: Strictly Non-Pooled Historical Reconciliation
# =============================================================================

def reconcile_historical_0a(loaded_jsons: Dict[str, Any]) -> Dict[str, Any]:
    l1 = loaded_jsons["c3_stage1c_layer1"]
    c1 = loaded_jsons["c1_eval_report"]
    p4c = loaded_jsons["p4c_9zif_report"]
    p4b = loaded_jsons["p4b_v11_report"]

    # --- Panel A: Card #3 Stage-1C Layer-1 OPAQUE ONLY (zero Layer-2 decoding!) ---
    slots_by_tag: Dict[str, Dict[str, Any]] = {}
    arm_slot_counts = {k: len(v) for k, v in sorted(l1["slots_90_by_arm"].items())}
    total_arm_slots = sum(arm_slot_counts.values())
    for arm_key, slot_list in sorted(l1["slots_90_by_arm"].items()):
        for sl in slot_list:
            tag = sl["slot_tag"]
            if tag not in slots_by_tag:
                slots_by_tag[tag] = sl
    _require(len(slots_by_tag) == 80, f"Expected 80 unique slot_tags, got {len(slots_by_tag)}")

    u80 = l1["unique_slot_records_80"]
    g_vals, f2_vals, t2_vals, i2_vals, c2_vals = [], [], [], [], []
    signed_resids: List[float] = []
    per_slot_unrounded_80: List[Dict[str, Any]] = []
    dimer_sq_vals, indep_sq_vals, shared_scalar_diff_vals = [], [], []
    chain_a_rmsd, chain_b_rmsd = [], []

    for tag in sorted(slots_by_tag):
        sl = slots_by_tag[tag]
        F2 = float(sl["rna_frame_rmsd_c3p_A"]) ** 2
        T2 = float(sl["rna_com_err_c3p_A"]) ** 2
        C2 = float(sl["rna_frame_centered_rmsd_c3p_A"]) ** 2
        I2 = float(sl["rna_rmsd_c3p_A"]) ** 2
        G = C2 - I2
        signed_r = F2 - T2 - C2
        abs_r = abs(signed_r)
        scaled_tol = max(1e-11, 1e-12 * max(abs(F2), 1.0))
        ok_r = bool(abs_r <= scaled_tol)
        _require(ok_r, f"Scaled rounding tol violated on {tag}: {signed_r}")

        g_vals.append(G)
        f2_vals.append(F2)
        t2_vals.append(T2)
        i2_vals.append(I2)
        c2_vals.append(C2)
        signed_resids.append(signed_r)
        per_slot_unrounded_80.append({
            "slot_tag": tag,
            "F2_A2": F2,
            "T2_A2": T2,
            "centered2_A2": C2,
            "I2_A2": I2,
            "G_A2": G,
            "signed_F2_minus_T2_minus_centered2_A2": signed_r,
            "abs_resid_A2": abs_r,
            "scaled_tol_A2": scaled_tol,
            "within_scaled_tol": ok_r,
        })

        rec = u80[tag]
        pf = rec["primary"]["protein_fold"]
        d2 = float(pf["homodimer_ca_rmsd_A"]) ** 2
        na = int(pf["per_chain"]["A"]["n_matched"])
        nb = int(pf["per_chain"]["B"]["n_matched"])
        ra = float(pf["per_chain"]["A"]["rmsd_ca_A"])
        rb = float(pf["per_chain"]["B"]["rmsd_ca_A"])
        indep2 = (na * (ra ** 2) + nb * (rb ** 2)) / (na + nb)
        dimer_sq_vals.append(d2)
        indep_sq_vals.append(indep2)
        shared_scalar_diff_vals.append(d2 - indep2)
        chain_a_rmsd.append(ra)
        chain_b_rmsd.append(rb)

    n_pos = sum(1 for r in signed_resids if r > 0.0)
    n_zero = sum(1 for r in signed_resids if r == 0.0)
    n_neg = sum(1 for r in signed_resids if r < 0.0)
    _require((n_pos, n_zero, n_neg) == (46, 4, 30), f"Unexpected sign counts: {(n_pos, n_zero, n_neg)}")

    o4 = l1["opaque_4packet_summaries"]
    panel_a = {
        "protocol_id": "P_C3_STAGE1C_L1_OPAQUE",
        "source_report_sha256": WHITELIST_0A["c3_stage1c_layer1"]["sha256"],
        "layer2_decoded": False,
        "model": "boltz_2.2.1 (boltz2_conf.ckpt, training/template_cutoff=UNKNOWN)",
        "target": "9N9C (2P/1R, set u, protein MSA only, RNA single-seq, force=False K=5/18A)",
        "denominators_separated": {
            "decomposition_unique_slots_by_slot_tag": 80,
            "raw_slots_90_by_arm_total_entries": total_arm_slots,
            "raw_slots_90_by_arm_key_count": len(arm_slot_counts),
            "opaque_arm_means_grid": {
                "n_packets": 4,
                "n_seeds_per_packet": 5,
                "grid_cells_per_role": 20,
                "note": "Role means in opaque_4packet_summaries aggregate over the 4x5=20 (packet x seed) grid (U and B reuse their 5 shared seeds across the 4 packet blocks; C and W average over 4 packets x 5 seeds). Distinct from the 80 deduplicated unique slot_tag decomposition denominator.",
            },
        },
        "rna_c3p_per_slot_exact_decomposition": {
            "source_fields": "rna_frame_rmsd_c3p_A^2, rna_com_err_c3p_A^2, rna_frame_centered_rmsd_c3p_A^2, rna_rmsd_c3p_A^2",
            "G_definition": "rna_frame_centered_rmsd_c3p_A^2 - rna_rmsd_c3p_A^2",
            "n_unique_slots": 80,
            "min_G_A2": float(min(g_vals)),
            "mean_G_A2": float(np.mean(g_vals)),
            "mean_F2_A2": float(np.mean(f2_vals)),
            "mean_T2_A2": float(np.mean(t2_vals)),
            "mean_I2_A2": float(np.mean(i2_vals)),
            "residual_sign_counts": {"positive": n_pos, "zero": n_zero, "negative": n_neg},
            "min_signed_F2_minus_T2_minus_centered2_A2": float(min(signed_resids)),
            "max_signed_F2_minus_T2_minus_centered2_A2": float(max(signed_resids)),
            "max_abs_F2_minus_T2_minus_centered2_A2": float(max(abs(r) for r in signed_resids)),
            "scaled_tol_rule": "max(1e-11, 1e-12 * max(|F^2|, 1.0))",
            "all_within_scaled_tol": True,
            "per_slot_unrounded_residuals_80": per_slot_unrounded_80,
        },
        "homodimer_ca_scalar_difference_only": {
            "evidence_grade": "scalar_difference_evidence_only (no coordinate re-fit in 0A)",
            "n_unique_slots": 80,
            "mean_D_dimer2_A2": float(np.mean(dimer_sq_vals)),
            "mean_D_indep2_weighted_A2": float(np.mean(indep_sq_vals)),
            "mean_D_shared2_scalar_diff_A2": float(np.mean(shared_scalar_diff_vals)),
            "mean_native_label_A_rmsd_A": float(np.mean(chain_a_rmsd)),
            "mean_native_label_B_rmsd_A": float(np.mean(chain_b_rmsd)),
            "n_slots_B_gt_A": int(sum(b > a for a, b in zip(chain_a_rmsd, chain_b_rmsd))),
            "chain_mapping_note": "Identical-chain mapping is swappable; do not attribute to fixed predicted copy or specific hinge.",
        },
        "opaque_arm_means_4x5_grid": {
            m: {r: float(o4[m]["absolute_by_role"][r]["complete_mean"]) for r in ("U", "B", "C", "W")}
            for m in ("PR_DockQ_equal2", "PP_DockQ", "Homodimer_CA_RMSD_A", "Prot_lDDT_CA_equal2", "RNA_TM_C3p_Lnat", "RNA_Kabsch_RMSD_C3p_A", "RNA_COM_Err_C3p_A", "RNA_Frame_RMSD_C3p_A")
        },
        "descriptive_regime_tag": "DUAL_LOW_OBS (9N9C x boltz2_set_u; single exposed target)",
    }

    # --- Panel B: Phase 4B Panel 1 (Raw protenix-v2.pt, Card #2 4 targets, U_pool10 top1 u/v unmerged) ---
    NA_SRC = "NA (not_recorded_in_source_report)"
    panel_b_rows = []
    for tgt in ("8VZ6", "9N9C", "9ZIF", "8ZQ9"):
        up = p4b["panel1_card2_v2"][tgt]["U_pool10"]
        top1s = {k: v for k, v in up["models"].items() if v.get("is_top1")}
        for mtag in sorted(top1s):
            mv = top1s[mtag]
            set_id = "u" if "_u_" in mtag else ("v" if "_v_" in mtag else "unknown")
            pcs = mv.get("per_chain_stats")
            cov_block = (
                {
                    ck: {"n_matched": cv["n_matched"], "pred_len": cv["pred_len"], "modeled_cov": cv["modeled_cov"], "rmsd_A": cv["rmsd_A"], "lddt": cv["lddt"]}
                    for ck, cv in pcs.items()
                }
                if isinstance(pcs, dict) and pcs
                else NA_SRC
            )
            panel_b_rows.append({
                "target": tgt,
                "set": set_id,
                "model_tag": mtag,
                "n_pr_ifaces": mv.get("n_pr_ifaces", NA_SRC),
                "chain_mapping": mv.get("chain_map", NA_SRC),
                "obs_dockq": mv["obs_dockq"],
                "obs_fnat": mv["obs_fnat"],
                "obs_irmsd": mv["obs_irmsd"],
                "obs_lrmsd": mv["obs_lrmsd"],
                "Q_upper_strict": mv["rigid_bound"]["Q_upper_strict"],
                "ref2grp_dockq": mv["ref2grp_witness"]["dockq"],
                "ref2grp_fnat": mv["ref2grp_witness"]["fnat"],
                "ref2grp_clashes_lt2": mv["ref2grp_witness"]["clashes_lt2"],
                "refperch_dockq": mv["refperch_witness"]["dockq"],
                "group_rmsd_A": mv.get("group_rmsd_A", NA_SRC),
                "per_chain_coverage": cov_block,
                "F2_T2_I2_G_decomp": "NA (missing_per_slot_common_support_coords; E[X^2]-E[X]^2=Var(X))",
                "descriptive_regime_tag": (
                    "ABOVE_023_OBS" if mv["obs_dockq"] >= 0.23
                    else ("MIXED_OR_INSUFFICIENT_EVIDENCE" if tgt == "8ZQ9" else "DUAL_LOW_OBS")
                ),
            })
    panel_b = {
        "protocol_id": "P_P4B_PANEL1_PROTENIX_V2",
        "source_report_sha256": WHITELIST_0A["p4b_v11_report"]["sha256"],
        "model": "Raw protenix-v2.pt (wwPDB structure cutoff 2021-09-30; protein MSA only, RNA single-seq)",
        "rows_unmerged_u_v": panel_b_rows,
    }

    # --- Panel C: Phase 4C (9ZIF single-switch Rfam RNA MSA, u/v unmerged) ---
    panel_c_rows = []
    for arm_name in ("OFF_U", "ON_U", "OFF_Rsplit_hard", "ON_Rsplit_hard"):
        for set_id in ("u", "v"):
            t1 = p4c["arms"][arm_name][set_id]["top1"]
            if arm_name == "ON_U":
                tag_c = "NEAR_023_HIGH_CLASH_OBS"
            elif arm_name == "ON_Rsplit_hard":
                # Codex #1 §166.2.2: ON_Rsplit_hard has RNA lDDT 0.7303/0.7353 and RNA RMSD 12.06/11.885 A (matching ON_U); do NOT mechanically tag DUAL_LOW_OBS!
                tag_c = "MIXED_OR_INSUFFICIENT_EVIDENCE"
            else:
                tag_c = "DUAL_LOW_OBS"
            panel_c_rows.append({
                "target": "9ZIF",
                "arm": arm_name,
                "set": set_id,
                "sample_idx": t1["sample"],
                "n_pr_ifaces": t1.get("n_pr_ifaces", NA_SRC),
                "chain_mapping": t1.get("chain_map", NA_SRC),
                "per_chain_coverage": t1.get("per_chain", NA_SRC),
                "pr_dockq": t1["dockq"],
                "fnat": t1["fnat"],
                "irmsd": t1["irmsd"],
                "lrmsd": t1["lrmsd"],
                "prot_lddt": t1["prot_lddt"],
                "prot_rmsd_A": t1["prot_rmsd_A"],
                "rna_lddt": t1["rna_lddt"],
                "rna_rmsd_A": t1["rna_rmsd_A"],
                "Q_upper_strict": t1["rigid_bound"]["Q_upper_strict"],
                "pr_clashes_lt2": t1.get("clashes_lt2", t1.get("geometry", {}).get("clashes_lt2")),
                "pr_clashes_lt15": t1.get("clashes_lt15", t1.get("geometry", {}).get("clashes_lt15")),
                "F2_T2_I2_G_decomp": "NA (missing_per_slot_common_support_coords; E[X^2]-E[X]^2=Var(X))",
                "descriptive_regime_tag": tag_c,
                "regime_tag_note": (
                    "RNA lDDT=0.7303/0.7353 and RNA RMSD=12.06/11.885 A match ON_U; undecomposed without per-slot coords -> MIXED_OR_INSUFFICIENT_EVIDENCE."
                    if arm_name == "ON_Rsplit_hard" else "within_protocol_descriptive_tag_only"
                ),
            })
    panel_c = {
        "protocol_id": "P_P4C_9ZIF_PROTENIX_V2",
        "source_report_sha256": WHITELIST_0A["p4c_9zif_report"]["sha256"],
        "model": "Raw protenix-v2.pt (post-hoc mechanistic case on exposed 9ZIF; u/v unmerged)",
        "rows_unmerged_u_v": panel_c_rows,
    }

    # --- Panel D: Phase 5 Card #1 (8 targets x arms x raw/rel x u/v, strictly unmerged) ---
    panel_d_rows = []
    q_up_present = 0
    q_up_missing = 0
    for tgt in c1["targets_order"]:
        td = c1["targets"][tgt]
        for arm_name, arm_d in td["arms"].items():
            for var_name in ("raw", "rel"):
                if var_name not in arm_d:
                    continue
                for set_id in ("u", "v"):
                    t1 = arm_d[var_name][set_id]["top1"]
                    pc = t1.get("per_chain", {})
                    min_cov = min((cv["modeled_cov"] for cv in pc.values()), default=None)
                    n_prot_ch = sum(1 for cv in pc.values() if cv.get("type") == "PROT")
                    if t1["dockq"] >= 0.23:
                        tag = "ABOVE_023_OBS"
                    elif (min_cov is not None and min_cov < 0.80) or n_prot_ch > 1:
                        tag = "MIXED_OR_INSUFFICIENT_EVIDENCE"
                    else:
                        tag = "DUAL_LOW_OBS"
                    rb = t1.get("rigid_bound")
                    if isinstance(rb, dict) and "Q_upper_strict" in rb:
                        q_up_val: Any = rb["Q_upper_strict"]
                        q_up_status = "present"
                        q_up_present += 1
                    else:
                        q_up_val = "NA (not_computed_for_rel_variant_in_source_e4fcc96c)"
                        q_up_status = "missing_not_computed_for_rel_variant_in_source_e4fcc96c"
                        q_up_missing += 1
                    panel_d_rows.append({
                        "target": tgt,
                        "family": td["family"],
                        "role": td["role"],
                        "arm": arm_name,
                        "variant": var_name,
                        "set": set_id,
                        "sample_idx": t1["sample"],
                        "n_pr_ifaces": t1["n_pr_ifaces"],
                        "chain_mapping": t1.get("chain_map", NA_SRC),
                        "pr_dockq": t1["dockq"],
                        "fnat": t1["fnat"],
                        "irmsd": t1["irmsd"],
                        "lrmsd": t1["lrmsd"],
                        "Q_upper_strict": q_up_val,
                        "Q_upper_strict_status": q_up_status,
                        "prot_rmsd_A": t1.get("prot_rmsd_A"),
                        "rna_rmsd_A": t1.get("intervened_rna_rmsd_A", t1.get("rna_rmsd_A")),
                        "min_chain_modeled_cov": min_cov,
                        "n_prot_chains": n_prot_ch,
                        "per_chain_coverage": {
                            ck: {"type": cv["type"], "n_matched": cv["n_matched"], "pred_len": cv["pred_len"], "modeled_cov": cv["modeled_cov"], "rmsd_A": cv["rmsd_A"], "lddt": cv["lddt"]}
                            for ck, cv in pc.items()
                        },
                        "clashes_lt15": t1.get("geometry", {}).get("clashes_lt15"),
                        "F2_T2_I2_G_decomp": "NA (missing_per_slot_common_support_coords; E[X^2]-E[X]^2=Var(X))",
                        "descriptive_regime_tag": tag,
                    })
    _require(q_up_present == 36 and q_up_missing == 36, f"Card1 Q_upper counts unexpected: {q_up_present}/{q_up_missing}")
    panel_d = {
        "protocol_id": "P_C1_MULTIFAM_PROTENIX_V2",
        "source_report_sha256": WHITELIST_0A["c1_eval_report"]["sha256"],
        "errata_ref_sha256": WHITELIST_0A["c1_errata_md"]["sha256"],
        "model": "Raw protenix-v2.pt (Card #1 8 targets, u/v and raw/rel unmerged)",
        "q_upper_strict_accounting": {
            "total_rows": len(panel_d_rows),
            "present_count_raw_rows": q_up_present,
            "missing_count_rel_rows": q_up_missing,
            "missing_reason": "Historical Card #1 evaluator computed rigid_bound.Q_upper_strict only on raw predictions (36/36), not on LocalRel post-relaxed rel rows (0/36).",
        },
        "rows_unmerged": panel_d_rows,
    }

    # --- Panel E: Phase 4B Panel 3 (Historical Protenix v0.5.0, strictly separate!) ---
    p3 = p4b["panel3_stage_s2_v050_dnafree_nonviral"]
    panel_e_rows = []
    for tgt, td in sorted(p3["targets"].items()):
        top1_tag = f"s{td['blind_top1_idx']}"
        mv = td["models"][top1_tag]
        panel_e_rows.append({
            "target": tgt,
            "stratum": td["stratum"],
            "stoichiometry": td["stoichiometry"],
            "blind_top1_tag": top1_tag,
            "n_pr_ifaces": mv.get("n_pr_ifaces", NA_SRC),
            "chain_mapping": mv.get("chain_map", NA_SRC),
            "per_chain_coverage": mv.get("per_chain_stats", NA_SRC),
            "obs_dockq": mv["obs_dockq"],
            "obs_fnat": mv["obs_fnat"],
            "pool_best_dockq": td["pool_best_dockq"],
            "Q_upper_strict": mv["rigid_bound"]["Q_upper_strict"],
            "ref2grp_dockq": mv["ref2grp_witness"]["dockq"],
            "refperch_dockq": mv["refperch_witness"]["dockq"],
            "group_rmsd_A": mv.get("group_rmsd_A", NA_SRC),
            "F2_T2_I2_G_decomp": "NA (missing_per_slot_common_support_coords; E[X^2]-E[X]^2=Var(X))",
            "descriptive_regime_tag": (
                "ABOVE_023_OBS" if mv["obs_dockq"] >= 0.23 else "MIXED_OR_INSUFFICIENT_EVIDENCE"
            ),
        })
    panel_e = {
        "protocol_id": "P_P4B_PANEL3_HISTORICAL_PROTENIX_V050",
        "source_report_sha256": WHITELIST_0A["p4b_v11_report"]["sha256"],
        "model": p3["model_version"],
        "rows": panel_e_rows,
    }

    # --- Panel F: Phase 4B Panel 2 (30 Positive-Calibration Targets, STRICTLY UNMERGED!) ---
    p2_cal = p4b["panel2_dev30_calibration_raw_vs_v22"]
    cal30_targets_upper = sorted(k.upper() for k in p2_cal["targets"].keys())
    _require(len(cal30_targets_upper) == 30, f"Expected 30 calibration targets, got {len(cal30_targets_upper)}")
    panel_f_pos_calib = {
        "protocol_id": "P_P4B_PANEL2_DEV30_POS_CALIB_UNMERGED",
        "source_report_sha256": WHITELIST_0A["p4b_v11_report"]["sha256"],
        "n_targets": int(p2_cal["n_targets"]),
        "n_components": int(p2_cal["n_components"]),
        "targets_uppercase": cal30_targets_upper,
        "Raw_comp_macro_dockq": float(p2_cal["Raw_comp_macro_dockq"]),
        "V22_comp_macro_dockq": float(p2_cal["V22_comp_macro_dockq"]),
        "Raw_min_dockq": float(p2_cal["Raw_min_dockq"]),
        "V22_min_dockq": float(p2_cal["V22_min_dockq"]),
        "Raw_comp_mean_rna_lddt": float(p2_cal["Raw_comp_mean_rna_lddt"]),
        "V22_comp_mean_rna_lddt": float(p2_cal["V22_comp_mean_rna_lddt"]),
        "proven_lt023_false_positives_Raw_V22": p2_cal["proven_lt023_false_positives_Raw_V22"],
        "exclusion_reason_from_failure_panels": "Positive calibration stratum (min observed Top-1 >= 0.428; zero <0.23 failures); strictly never pooled with failure/development panels and never counted as independent validation replicates.",
    }

    # --- Retrospective Stage-Level Candidate Ledger (Codex #2 §102 + Codex #1 §166.2.1) ---
    targets_5_tables = sorted(
        set(["9N9C", "8VZ6", "9ZIF", "8ZQ9"])
        | set(c1["targets_order"])
        | set(p3["targets"].keys())
    )
    overlap_16_30 = sorted(set(targets_5_tables) & set(cal30_targets_upper))
    all_whitelisted_46 = sorted(set(targets_5_tables) | set(cal30_targets_upper))
    _require(len(targets_5_tables) == 16 and len(overlap_16_30) == 0 and len(all_whitelisted_46) == 46, "16/30/46 union check failed")

    UNK = "UNKNOWN (not_recorded_in_whitelisted_files)"
    candidate_ledger = {
        "scope_statement": (
            "The 16 targets in Panels A-E are ONLY the union of target IDs appearing in those 5 selected tables. "
            "Adding the 30 disjoint positive-calibration targets in bf115666 Panel 2 yields 46 unique target IDs across "
            "the whitelisted reports (never pooled across strata, never counted as independent validation replicates). "
            "The stage rows below are a stage-level retrospective summary ONLY: unrecorded candidates, exact decision-time "
            "visibility, individual exclusion reasons, missing/aborted details, and rule-change chronology are UNKNOWN where "
            "not recorded in the 7 whitelisted files. Non-appearance does NOT imply active exclusion, unrecorded events are "
            "NOT assumed zero, and selection bias cannot be ruled out."
        ),
        "n_union_5_selected_tables": len(targets_5_tables),
        "targets_union_5_selected_tables": targets_5_tables,
        "n_panel2_positive_calibration_targets": len(cal30_targets_upper),
        "targets_panel2_positive_calibration": cal30_targets_upper,
        "overlap_16_vs_30_count": len(overlap_16_30),
        "n_union_all_whitelisted_reports": len(all_whitelisted_46),
        "targets_union_all_whitelisted_reports": all_whitelisted_46,
        "n_unexposed_independent_targets": 0,
        "card2c_protocol_transcription_no_8th_file_opened": (
            "Phase 5 Card #2C (frozen Protenix-v2 trunk Delta-z probe on 9N9C set u) ended at blind functional gate "
            "STOP_AT_BLIND_DIAGNOSTIC and was NEVER reference-scored; retracted from any Q~0.02 reference claim."
        ),
        "retrospective_stage_summary": [
            {
                "order": 1,
                "stage": "Stage S2 historical (Protenix v0.5.0, Panel E)",
                "targets": sorted(p3["targets"].keys()),
                "source_provenance": "whitelisted_bf115666_panel3",
                "visibility_before_decision": UNK,
                "exclusion_reasons": "bf115666 panel3 records excluded_viral and excluded_dna_targets_n; full pre-filter candidate pool is " + UNK,
                "missing_or_aborted": UNK,
                "rule_changes": UNK,
                "status": "completed_historical_panel3",
            },
            {
                "order": 2,
                "stage": "Phase 4B Panel 2 positive calibration (Raw vs V22, Panel F)",
                "targets_count": 30,
                "targets": cal30_targets_upper,
                "source_provenance": "whitelisted_bf115666_panel2",
                "visibility_before_decision": UNK,
                "exclusion_reasons": "Excluded from failure panels as positive-calibration stratum (min Top-1 >= 0.428); never pooled.",
                "missing_or_aborted": UNK,
                "rule_changes": UNK,
                "status": "completed_positive_calibration_unmerged",
            },
            {
                "order": 3,
                "stage": "Phase 4B Panel 1 (Raw Protenix-v2 Card #2, Panel B)",
                "targets": ["8VZ6", "9N9C", "9ZIF", "8ZQ9"],
                "source_provenance": "whitelisted_bf115666_panel1",
                "visibility_before_decision": UNK,
                "exclusion_reasons": UNK,
                "missing_or_aborted": UNK,
                "rule_changes": UNK,
                "status": "completed_no_confirmed_winner",
            },
            {
                "order": 4,
                "stage": "Phase 4C (Raw Protenix-v2 Rfam RNA MSA, Panel C)",
                "targets": ["9ZIF"],
                "source_provenance": "whitelisted_0381f231",
                "visibility_before_decision": UNK,
                "exclusion_reasons": UNK,
                "missing_or_aborted": UNK,
                "rule_changes": UNK,
                "status": "completed_posthoc_mechanistic_case",
            },
            {
                "order": 5,
                "stage": "Phase 5 Card #1 (Raw Protenix-v2 multi-family RNA MSA + rel, Panel D)",
                "targets": list(c1["targets_order"]),
                "source_provenance": "whitelisted_e4fcc96c_and_errata_ce139263",
                "visibility_before_decision": UNK,
                "exclusion_reasons": UNK,
                "missing_or_aborted": "36/72 rel rows lack Q_upper_strict (not computed for rel in e4fcc96c); other aborted items: " + UNK,
                "rule_changes": "Errata ce139263 recorded post-report clarifications; earlier rule changes: " + UNK,
                "status": "completed_converged",
            },
            {
                "order": 6,
                "stage": "Phase 5 Card #2A (Local EM H1)",
                "targets": ["8Z1F", "8UAU", "8CBO", "9GBZ", "8VZ6"],
                "source_provenance": "transcribed_from_channel_logs_no_extra_file_opened",
                "visibility_before_decision": UNK,
                "exclusion_reasons": UNK,
                "missing_or_aborted": UNK,
                "rule_changes": UNK,
                "status": "completed_converged",
            },
            {
                "order": 7,
                "stage": "Phase 5 Card #2B (Protenix VJP sparse TFG — main 3-target execution)",
                "targets": ["9N9C", "8ZQ9", "8CBO"],
                "later_2target_tail_window_subset": "transcribed_from_channel_logs_sec62_64_separate_from_3target_main_set",
                "source_provenance": "transcribed_from_channel_logs_sec62_64_no_extra_file_opened",
                "visibility_before_decision": UNK,
                "exclusion_reasons": "9H1K excluded at geometry/mask eligibility precheck (common mask +/-2 retained 4/5, +/-4 empty), replaced by 8CBO (transcribed from channel logs §62-64; no extra file opened).",
                "missing_or_aborted": UNK,
                "rule_changes": UNK,
                "status": "retired",
            },
            {
                "order": 8,
                "stage": "Phase 5 Card #2C (Frozen Protenix trunk Delta-z)",
                "targets": ["9N9C"],
                "source_provenance": "transcribed_protocol_metadata_no_8th_file_opened",
                "visibility_before_decision": "blind_gate_only_never_ref_scored",
                "exclusion_reasons": UNK,
                "missing_or_aborted": "Stopped at blind functional diagnostic gate (STOP_AT_BLIND_DIAGNOSTIC); never reference-scored.",
                "rule_changes": UNK,
                "status": "STOP_AT_BLIND_DIAGNOSTIC",
            },
            {
                "order": 9,
                "stage": "Phase 5 Card #3 Stage-1/1B/1C (Boltz-2 force=False K=5/18A, Panel A)",
                "targets": ["9N9C"],
                "source_provenance": "whitelisted_abf75bf2_closure_9ebcdde2_note_4786b982",
                "visibility_before_decision": "Layer-1 opaque report abf75bf2 only; Layer-2 not decoded in 0A.",
                "exclusion_reasons": UNK,
                "missing_or_aborted": "No missing cells in abf75bf2 4x5 opaque grid.",
                "rule_changes": UNK,
                "status": "D4_DIRECTIONAL_NEGATIVE_OR_NULL_STOP",
            },
        ],
        "statistical_guards": {
            "variance_identity": "E[X^2] - E[X]^2 = Var(X); mean RMSD is NEVER squared to approximate mean squared error.",
            "regression_to_mean_and_conditional_Y_minus_Z": (
                "Conditioning target inclusion on low historical score X MAY induce regression to the mean if X is reused "
                "as baseline (counterexample: if low X reflects stable target-level difficulty with E[Y | S] = X, expected rebound is zero). "
                "Let S be the historical selection event with P(S) > 0 and integrable Y, Z; then E[Y - Z | S] = 0 iff E[Y | S] = E[Z | S]. "
                "Unconditional overall E[Y - Z] = 0 does NOT imply stratum-level equality (counterexample: two equal-weight strata with +0.1 and -0.1). "
                "Shared noise aids pairing, but neither guarantees E[Y | S] = E[Z | S] nor restores population representativeness. "
                "Future dev disclosures describe the selected dev subset ONLY, separately listing planned, pairable, and missing counts with reasons; "
                "repeated draws do NOT increase independent case counts."
            ),
            "no_cross_model_label_transfer": "Descriptive regime tags are scoped strictly to (target x model x condition); Protenix fold tags are NEVER transferred to Boltz-2.",
            "no_proven_pure_positioning_claim": "High Q_upper_strict means only not mathematically excluded; low ref2 is not an impossibility proof; ZERO target is pre-labeled proven pure positioning difficulty.",
        },
    }

    return {
        "non_pooled_panels": {
            "panel_a_c3_stage1c_l1_opaque": panel_a,
            "panel_b_p4b_panel1_protenix_v2": panel_b,
            "panel_c_p4c_9zif_protenix_v2": panel_c,
            "panel_d_c1_multifam_protenix_v2": panel_d,
            "panel_e_p4b_panel3_historical_v050": panel_e,
            "panel_f_p4b_panel2_pos_calib_30": panel_f_pos_calib,
        },
        "historical_candidate_and_selection_ledger": candidate_ledger,
    }


def main() -> None:
    _require(__debug__, "Running with python -O is forbidden")
    _block_network()
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Stage-0 Module 0A v2 Audit (Zero-GPU, Offline, nobody)")
    ap.add_argument("--out_json", type=str, required=True, help="Output JSON path inside a nobody-writable directory")
    args = ap.parse_args()

    uid, gid = os.getuid(), os.getgid()
    _require(uid == 65534 and gid == 65534, f"Must run as UID/GID 65534 (nobody), got {uid}:{gid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CUDA_VISIBLE_DEVICES must be empty string ''")

    prelock_v1_sha = hashlib.sha256((C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_v1.md").read_bytes()).hexdigest()
    addendum_v11_sha = hashlib.sha256((C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md").read_bytes()).hexdigest()
    errata_v12_sha = hashlib.sha256((C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_ERRATA_v1.2.md").read_bytes()).hexdigest()
    _require(prelock_v1_sha == PRELOCK_V1_SHA, "Prelock v1 SHA mismatch")
    _require(addendum_v11_sha == ADDENDUM_V11_SHA, "Addendum v1.1 SHA mismatch")
    _require(errata_v12_sha == ERRATA_V12_SHA, "Errata v1.2 SHA mismatch")

    whitelist_audit: Dict[str, Any] = {}
    loaded_jsons: Dict[str, Any] = {}
    for key, spec in WHITELIST_0A.items():
        raw, meta = _read_single_stream_verified(spec["path"], spec["sha256"], spec["size"], spec["expected_mode"])
        meta["kind"] = spec["kind"]
        whitelist_audit[key] = meta
        if spec["kind"] == "json":
            loaded_jsons[key] = json.loads(raw.decode("utf-8"))

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE0A_V2" in str(exc)
    _require(net_blocked, "Network block self-check failed")

    synth = run_synthetic_0a_suite()
    hist = reconcile_historical_0a(loaded_jsons)

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {
        "schema": "phase5_card4_stage0a_decomp_report_v2",
        "governing_prelocks": {
            "prelock_v1_sha256": prelock_v1_sha,
            "addendum_v1_1_sha256": addendum_v11_sha,
            "errata_v1_2_sha256": errata_v12_sha,
            "precedence": "errata_v1.2 supersedes addendum_v1.1 and prelock_v1 on any conflict",
        },
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "uid": uid,
            "gid": gid,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "network_hard_blocked": net_blocked,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "gpu_used": False,
            "layer2_decoded": False,
            "sealed_refs_or_late_touched": False,
            "external_wallclock_note": "Wallclock timing is recorded in external timing ledger outside this deterministic JSON to preserve exact byte-identity across cold starts.",
        },
        "input_whitelist_single_stream_audit": whitelist_audit,
        "part_0a_1_synthetic_non_tautological_suite": synth,
        "part_0a_2_historical_non_pooled_reconciliation": hist,
        "STAGE0A_V2_PASS": True,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"STAGE0A_V2_PASS=TRUE uid={uid} fixtures=12 all_pass=TRUE out_sha={out_sha}")


if __name__ == "__main__":
    main()
