#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Shared FP64 Math, SO(3) Geometry, Scattering Physics,
and Closed-Interval Algebra (`card8_gate0b_common_v1.py`).

Pure zero-data mathematical primitives (zero real PDBs, zero sequences, zero network, zero GPU).
Strictly obeys PHASE7_CARD8_GATE0_PRELOCK_V1_0.md (220ebe67...) and Execution Annex v1.0.

Note: NumPy is lazily imported ONLY inside SO(3)/Debye/GLS functions so Gate 0B-3
exact closed-interval commit/decode workers execute in pure Python stdlib without
NumPy startup overhead while maintaining 100% OS-level isolated subprocess execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Locked numeric constants (bound 100% verbatim to PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0)
SCALE_L: float = 10.0
EPS_ORTHO: float = 1e-6
EPS_DET: float = 1e-6
POS_TOL_T: float = 0.1 * SCALE_L        # 1.0
POS_TOL_DEG: float = 15.0
DUAL_SEP_T: float = 0.2 * SCALE_L       # 2.0
DUAL_SEP_DEG: float = 30.0

# Physically scaled dimensionless scattering q-grid: q * L in [0.4, 16.0] (Debye mid-q interference band)
# 40 uniform points: q_work = [0.04 .. 1.12] (28 pts), q_hold = [1.16 .. 1.60] (12 pts)
Q_FULL_LIST: List[float] = [round(0.04 * (k + 1), 6) for k in range(40)]
Q_WORK_N: int = 28
Q_WORK_LIST: List[float] = Q_FULL_LIST[:Q_WORK_N]
Q_HOLD_LIST: List[float] = Q_FULL_LIST[Q_WORK_N:]
SUBBEAD_DELTA: float = 0.025 * SCALE_L  # 0.25
SIGMA_SUB_TRUE: float = 0.14
SIGMA_WORK_FF: float = 0.12
SCAT_RHO_AR1: float = 0.35
SCAT_REL_NOISE: float = 0.008
TAU_INFEAS_CHI2_DOF: float = 12.0
TAU_NEAR_DEG_SEP: float = 4.0
TAU_CHI2_GAP: float = 6.0


def _np():
    import numpy as np
    return np


def __getattr__(name: str) -> Any:
    if name == "Q_FULL":
        return _np().asarray(Q_FULL_LIST, dtype=_np().float64)
    if name == "Q_WORK":
        return _np().asarray(Q_WORK_LIST, dtype=_np().float64)
    if name == "Q_HOLD":
        return _np().asarray(Q_HOLD_LIST, dtype=_np().float64)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ============================================================================
# Pure-Python Deterministic JSON, SHA-256, & Strict Finite / No-Duplicate I/O
# ============================================================================

def assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"ERR_NONFINITE_FLOAT at {path}: {obj}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_all_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
        return
    if "numpy" in sys.modules:
        np = sys.modules["numpy"]
        if isinstance(obj, np.floating):
            if not math.isfinite(float(obj)):
                raise ValueError(f"ERR_NONFINITE_NP_FLOAT at {path}: {obj}")
            return
        if isinstance(obj, np.integer):
            return
        if isinstance(obj, np.ndarray):
            if not np.all(np.isfinite(obj)):
                raise ValueError(f"ERR_NONFINITE_ARRAY at {path}")
            return
    raise TypeError(f"ERR_UNSUPPORTED_JSON_TYPE at {path}: {type(obj).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    assert_all_finite(obj)
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json_strict_no_dup(raw_bytes: bytes) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"ERR_DUPLICATE_JSON_KEY:{k}")
            out[k] = v
        return out

    def _no_nan(tok: str) -> Any:
        raise ValueError(f"ERR_NONFINITE_JSON_CONST:{tok}")

    obj = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_no_dup, parse_constant=_no_nan)
    assert_all_finite(obj)
    return obj


def derive_seed(namespace: str, *parts: Any) -> int:
    key = "|".join([namespace] + [str(p) for p in parts]).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "big") % ((1 << 63) - 1)


def canonical_restraint_signature(restraints: List[Dict[str, Any]]) -> str:
    """Order-invariant canonical digest of a restraint list (detecting identity permutations)."""
    norm = []
    for r in restraints:
        item: Dict[str, Any] = {"kind": r["kind"]}
        if "p_idx" in r:
            item["p_idx"] = int(r["p_idx"])
        if "r_idx" in r:
            item["r_idx"] = int(r["r_idx"])
        if "p_indices" in r:
            item["p_indices"] = sorted(int(x) for x in r["p_indices"])
        if "r_indices" in r:
            item["r_indices"] = sorted(int(x) for x in r["r_indices"])
        if "value" in r:
            item["value"] = round(float(r["value"]), 8)
        if "upper_bound" in r:
            item["upper_bound"] = round(float(r["upper_bound"]), 8)
        if "tol" in r:
            item["tol"] = round(float(r["tol"]), 8)
        norm.append(item)
    norm.sort(key=lambda x: json.dumps(x, sort_keys=True))
    return sha256_canonical(norm)


# ============================================================================
# Pure-Python Exact Closed-Interval Algebra for Gate 0B-3 Universal-Quantifier
# ============================================================================

def intervals_overlap_closed(a: Tuple[float, float], b: Tuple[float, float], eps: float = 0.0) -> bool:
    """Closed intervals [a0, a1] and [b0, b1] overlap if max(a0,b0) <= min(a1,b1) + eps (touching counts as overlapping!)."""
    return max(float(a[0]), float(b[0])) <= min(float(a[1]), float(b[1])) + eps


def point_in_closed_interval(y: float, iv: Tuple[float, float]) -> bool:
    return float(iv[0]) <= float(y) <= float(iv[1])


def enumerate_interval_partition_test_points(intervals: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
    """
    Given a finite list of closed intervals {[l_k, u_k]}, partition R into exact endpoints
    and open segments between consecutive distinct endpoints.
    Returns every exact endpoint AND the exact midpoint of every non-empty open segment
    (exact universal test set for any decoder whose decision depends solely on membership in {[l_k, u_k]}).
    """
    pts = sorted({float(x) for iv in intervals for x in (iv[0], iv[1])})
    out: List[Dict[str, Any]] = []
    for idx, p in enumerate(pts):
        out.append({"y": p, "kind": "endpoint"})
        if idx + 1 < len(pts):
            mid = 0.5 * (p + pts[idx + 1])
            if p < mid < pts[idx + 1]:
                out.append({"y": mid, "kind": "open_segment_mid", "seg": [p, pts[idx + 1]]})
    return out


def compatible_classes_for_y(
    cand_intervals: Dict[str, Tuple[float, float]],
    cand_to_class: Dict[str, str],
    y: float,
) -> List[str]:
    """Exact C_d(y): sorted unique physical symmetry equivalence classes compatible with y."""
    classes = set()
    for cid, iv in cand_intervals.items():
        if point_in_closed_interval(y, iv):
            classes.add(cand_to_class[cid])
    return sorted(classes)


def exact_decoder_decision(compat_classes: List[str]) -> Dict[str, Any]:
    """
    Mandatory Shared Exact Compatible-Set Decoder (Pre-Lock v1.0 §4.2):
      |C| == 0 -> REFUSED_INFEASIBLE
      |C| == 1 -> UNIQUE_CLASS (mandatory; zero selective abstention!)
      |C| > 1  -> AMBIGUOUS_MULTI_CLASS
    """
    n = len(compat_classes)
    if n == 0:
        return {"status": "REFUSED_INFEASIBLE", "selected_class": None, "compatible_classes": []}
    if n == 1:
        return {"status": "UNIQUE_CLASS", "selected_class": compat_classes[0], "compatible_classes": list(compat_classes)}
    return {"status": "AMBIGUOUS_MULTI_CLASS", "selected_class": None, "compatible_classes": list(compat_classes)}


def exact_universal_robust_check_for_probe(
    cand_intervals: Dict[str, Tuple[float, float]],
    cand_to_class: Dict[str, str],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_allowed_iv: Tuple[float, float],
    world_neg_allowed_iv: Tuple[float, float],
) -> Dict[str, Any]:
    """
    Exact verifier-side universal quantification over ALL allowed responses y in world+ and world-:
      I^w(d) = min_{y in allowed_iv_w} 1{C_d(y) == {true_class_w}}
      H(d)   = min(I^+(d), I^-(d))
    Checks EVERY endpoint and EVERY open-segment midpoint intersecting each world's allowed interval.
    """
    all_ivs = list(cand_intervals.values()) + [world_pos_allowed_iv, world_neg_allowed_iv]
    test_pts = enumerate_interval_partition_test_points(all_ivs)

    def _eval_world(w_class: str, w_iv: Tuple[float, float]) -> Tuple[int, List[Dict[str, Any]]]:
        checked = []
        ok_all = 1
        for tp in test_pts:
            y = tp["y"]
            if point_in_closed_interval(y, w_iv):
                cc = compatible_classes_for_y(cand_intervals, cand_to_class, y)
                dec = exact_decoder_decision(cc)
                ok = int(dec["status"] == "UNIQUE_CLASS" and dec["selected_class"] == w_class)
                if ok == 0:
                    ok_all = 0
                checked.append({"y": y, "kind": tp["kind"], "compat_classes": cc, "ok": ok})
        if not checked:
            ok_all = 0
        return ok_all, checked

    i_pos, chk_pos = _eval_world(world_pos_class, world_pos_allowed_iv)
    i_neg, chk_neg = _eval_world(world_neg_class, world_neg_allowed_iv)
    return {
        "I_pos": i_pos,
        "I_neg": i_neg,
        "H": min(i_pos, i_neg),
        "n_pts_pos": len(chk_pos),
        "n_pts_neg": len(chk_neg),
        "checked_pos": chk_pos,
        "checked_neg": chk_neg,
    }


def worst_case_surviving_classes_blind(
    cand_intervals: Dict[str, Tuple[float, float]],
    cand_to_class: Dict[str, str],
) -> Tuple[int, float]:
    """
    Purely blind (truth-free!) active-selection objective for a catalog probe d:
      1. W(d) = max_{y in Union_c I(c, d)} |C_d(y)|  (minimize worst-case surviving equivalence classes!)
      2. margin(d) = min_{class(c1) != class(c2)} gap(I(c1, d), I(c2, d))  (maximize separation margin!)
    """
    all_ivs = list(cand_intervals.values())
    if not all_ivs:
        return (999999, -1e9)
    test_pts = enumerate_interval_partition_test_points(all_ivs)
    w_max = 0
    for tp in test_pts:
        y = tp["y"]
        cc = compatible_classes_for_y(cand_intervals, cand_to_class, y)
        if len(cc) > w_max:
            w_max = len(cc)
    cids = sorted(cand_intervals.keys())
    min_gap = float("inf")
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            if cand_to_class[cids[i]] == cand_to_class[cids[j]]:
                continue
            a0, a1 = cand_intervals[cids[i]]
            b0, b1 = cand_intervals[cids[j]]
            gap = max(b0 - a1, a0 - b1)
            if gap < min_gap:
                min_gap = gap
    if not math.isfinite(min_gap):
        min_gap = 0.0
    return (w_max, float(min_gap))


# ============================================================================
# Lazy-NumPy SO(3) Geometry, Symmetry Quotient, Restraints, & Debye Scattering
# ============================================================================

def validate_so3(R: Any, eps_ortho: float = EPS_ORTHO, eps_det: float = EPS_DET) -> Dict[str, Any]:
    """Strict SO(3) check: finite, ||R^T R - I||_F <= eps_ortho, det > 0, |det - 1| <= eps_det."""
    np = _np()
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        return {"ok": False, "reason": "BAD_SHAPE_OR_NONFINITE", "ortho_err": None, "det": None}
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3, dtype=np.float64), ord="fro"))
    det = float(np.linalg.det(R))
    if det <= 0.0:
        return {"ok": False, "reason": "REFLECTION_OR_SINGULAR_DET_LE_0", "ortho_err": ortho_err, "det": det}
    if ortho_err > eps_ortho:
        return {"ok": False, "reason": "NON_ORTHOGONAL", "ortho_err": ortho_err, "det": det}
    if abs(det - 1.0) > eps_det:
        return {"ok": False, "reason": "DET_OUT_OF_TOL", "ortho_err": ortho_err, "det": det}
    return {"ok": True, "reason": "OK", "ortho_err": ortho_err, "det": det}


def project_so3(M: Any) -> Any:
    """Closest proper rotation matrix R in SO(3) (det(R) = +1) via SVD."""
    np = _np()
    M = np.asarray(M, dtype=np.float64)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def rot_angle_deg(R1: Any, R2: Any) -> float:
    np = _np()
    R1 = np.asarray(R1, dtype=np.float64)
    R2 = np.asarray(R2, dtype=np.float64)
    tr = float(np.trace(R1.T @ R2))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return float(math.degrees(math.acos(c)))


def axis_angle_to_so3(axis: Sequence[float], angle_rad: float) -> Any:
    np = _np()
    v = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-15 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    k = v / n
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def random_so3(rng: Any) -> Any:
    """Uniform Haar random rotation matrix via normalized Gaussian quaternion."""
    np = _np()
    q = rng.normal(size=4)
    q = q / float(np.linalg.norm(q))
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return project_so3(R)


def apply_pose(points: Any, R: Any, t: Any) -> Any:
    return (points @ R.T) + t[None, :]


def compose_rigid(Q: Any, u: Any, R: Any, t: Any) -> Tuple[Any, Any]:
    """Apply common world rigid transform (Q, u) to pose (R, t) -> (Q R, Q t + u)."""
    return project_so3(Q @ R), (Q @ t + u)


def invert_common_rigid(Q: Any, u: Any, R: Any, t: Any) -> Tuple[Any, Any]:
    """Apply inverse common world rigid transform (Q^T, -Q^T u) to (R, t)."""
    Qt = Q.T
    return project_so3(Qt @ R), (Qt @ (t - u))


def apply_symmetry_to_pose(R: Any, t: Any, sym_op: Dict[str, Any]) -> Tuple[Any, Any]:
    np = _np()
    Rf = np.asarray(sym_op.get("R_fix", np.eye(3)), dtype=np.float64)
    tf = np.asarray(sym_op.get("t_fix", np.zeros(3)), dtype=np.float64)
    Rm = np.asarray(sym_op.get("R_mob", np.eye(3)), dtype=np.float64)
    tm = np.asarray(sym_op.get("t_mob", np.zeros(3)), dtype=np.float64)
    return project_so3(Rf @ R @ Rm), (Rf @ (t + R @ tm) + tf)


def same_transform_pose_match(
    R_hat: Any,
    t_hat: Any,
    R_ref: Any,
    t_ref: Any,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
    tol_t: float = POS_TOL_T,
    tol_deg: float = POS_TOL_DEG,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.0 §1.4: ONE SINGLE allowed symmetry op g must satisfy BOTH
    ||t_hat - t_ref(g)|| <= tol_t AND angle(R_hat, R_ref(g)) <= tol_deg simultaneously.
    """
    np = _np()
    ops = sym_ops if sym_ops else [{"name": "identity"}]
    best_norm_err = float("inf")
    best_rec: Dict[str, Any] = {"matched": False, "t_err": float("inf"), "rot_err_deg": float("inf"), "sym_name": None}
    for op in ops:
        Rg, tg = apply_symmetry_to_pose(R_ref, t_ref, op)
        te = float(np.linalg.norm(t_hat - tg))
        re = rot_angle_deg(R_hat, Rg)
        ok = (te <= tol_t) and (re <= tol_deg)
        score = max(te / max(tol_t, 1e-12), re / max(tol_deg, 1e-12))
        if ok and (not best_rec["matched"] or score < best_norm_err):
            best_norm_err = score
            best_rec = {"matched": True, "t_err": te, "rot_err_deg": re, "sym_name": op.get("name", "op")}
        elif (not best_rec["matched"]) and score < best_norm_err:
            best_norm_err = score
            best_rec = {"matched": False, "t_err": te, "rot_err_deg": re, "sym_name": op.get("name", "op")}
    return best_rec


def poses_disjoint_under_symmetry(
    R1: Any,
    t1: Any,
    R2: Any,
    t2: Any,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
    sep_t: float = DUAL_SEP_T,
    sep_deg: float = DUAL_SEP_DEG,
) -> bool:
    """True iff across EVERY allowed symmetry op g, ||t1 - t2(g)|| > sep_t OR angle(R1, R2(g)) > sep_deg."""
    np = _np()
    ops = sym_ops if sym_ops else [{"name": "identity"}]
    for op in ops:
        Rg, tg = apply_symmetry_to_pose(R2, t2, op)
        te = float(np.linalg.norm(t1 - tg))
        re = rot_angle_deg(R1, Rg)
        if not ((te > sep_t) or (re > sep_deg)):
            return False
    return True


def evaluate_restraint_value(
    restraint: Dict[str, Any],
    P: Any,
    R_local: Any,
    R: Any,
    t: Any,
) -> float:
    """Compute nominal scalar distance/metric for a restraint under pose (R, t)."""
    np = _np()
    R_mob = apply_pose(R_local, R, t)
    kind = restraint["kind"]
    if kind in ("dist_exact", "dist_upper"):
        a = P[int(restraint["p_idx"])]
        b = R_mob[int(restraint["r_idx"])]
        return float(np.linalg.norm(b - a))
    if kind == "half_sq_dist":
        a = P[int(restraint["p_idx"])]
        b = R_mob[int(restraint["r_idx"])]
        d = b - a
        return float(0.5 * np.dot(d, d))
    if kind == "sq_dist":
        a = P[int(restraint["p_idx"])]
        b = R_mob[int(restraint["r_idx"])]
        d = b - a
        return float(np.dot(d, d))
    if kind == "air_patch":
        p_idx = [int(i) for i in restraint["p_indices"]]
        r_idx = [int(j) for j in restraint["r_indices"]]
        diffs = P[p_idx][:, None, :] - R_mob[r_idx][None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        return float(np.min(dists))
    raise ValueError(f"ERR_UNKNOWN_RESTRAINT_KIND:{kind}")


def restraint_violation(
    restraint: Dict[str, Any],
    P: Any,
    R_local: Any,
    R: Any,
    t: Any,
) -> float:
    """Return 0.0 if pose satisfies working restraint tolerance, else positive excess."""
    val = evaluate_restraint_value(restraint, P, R_local, R, t)
    kind = restraint["kind"]
    if kind in ("dist_exact", "half_sq_dist", "sq_dist"):
        target = float(restraint["value"])
        tol = float(restraint["tol"])
        return max(0.0, abs(val - target) - tol)
    if kind in ("dist_upper", "air_patch"):
        ub = float(restraint["upper_bound"])
        tol = float(restraint.get("tol", 0.0))
        return max(0.0, val - (ub + tol))
    raise ValueError(f"ERR_UNKNOWN_RESTRAINT_KIND:{kind}")


def debye_scattering(
    coords: Any,
    weights: Any,
    q_grid: Any,
    sigma_ff: float,
) -> Any:
    """Exact FP64 Debye scattering I(q) = f(q)^2 * sum_{i,j} w_i w_j sin(q r_ij)/(q r_ij)."""
    np = _np()
    coords = np.asarray(coords, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    q = np.asarray(q_grid, dtype=np.float64)
    n = coords.shape[0]
    diffs = coords[:, None, :] - coords[None, :, :]
    r = np.linalg.norm(diffs, axis=-1)
    ww = np.outer(w, w)
    iu, ju = np.triu_indices(n, k=1)
    r_pair = r[iu, ju]
    w_pair = 2.0 * ww[iu, ju]
    diag_sum = float(np.sum(w * w))
    qr = q[:, None] * r_pair[None, :]
    sinc_vals = np.where(qr > 1e-12, np.sin(qr) / np.where(qr > 1e-12, qr, 1.0), 1.0)
    raw = diag_sum + sinc_vals @ w_pair
    ff2 = np.exp(-(q * sigma_ff) ** 2)
    return raw * ff2


def expand_subbeads_hetero(coords: Any, weights: Any, delta: float = SUBBEAD_DELTA) -> Tuple[Any, Any]:
    """Deterministic tetrahedral 4-sub-bead expansion per bead (heterogeneous forward generator)."""
    np = _np()
    offsets = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) * (delta / math.sqrt(3.0))
    sub_c = (coords[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    sub_w = np.repeat(weights / 4.0, 4)
    return sub_c, sub_w


def build_ar1_cov(I_ref: Any, rel_sigma: float = SCAT_REL_NOISE, rho: float = SCAT_RHO_AR1) -> Any:
    """Positive-definite AR(1) correlated scattering noise covariance on a q-block."""
    np = _np()
    I_ref = np.asarray(I_ref, dtype=np.float64)
    n = I_ref.shape[0]
    floor = max(1e-4 * float(np.max(np.abs(I_ref))), 1e-6)
    sig = np.maximum(rel_sigma * np.abs(I_ref), floor)
    idx = np.arange(n)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    return corr * np.outer(sig, sig)


def whitened_nuisance_fit(
    I_obs: Any,
    I_model: Any,
    q_grid: Any,
    cov_work: Any,
) -> Dict[str, Any]:
    """
    Fit I_obs ≈ alpha * I_model + beta0 + beta1 * q under whitened covariance cov_work,
    enforcing alpha >= 1e-6 (non-negative physical scale).
    Returns chi2, fitted params, nuisance-projected whitened model m_perp, and whitener/projector matrices.
    """
    np = _np()
    L_chol = np.linalg.cholesky(cov_work)
    Linv = np.linalg.inv(L_chol)
    y_w = Linv @ I_obs
    m_w = Linv @ I_model
    N_mat = np.column_stack([np.ones_like(q_grid), q_grid])
    Nw = Linv @ N_mat
    X = np.column_stack([m_w, Nw])
    theta, _, _, _ = np.linalg.lstsq(X, y_w, rcond=None)
    if theta[0] < 1e-6:
        alpha = 1e-6
        beta, _, _, _ = np.linalg.lstsq(Nw, y_w - alpha * m_w, rcond=None)
        theta = np.array([alpha, beta[0], beta[1]], dtype=np.float64)
    resid = y_w - X @ theta
    chi2 = float(np.dot(resid, resid))
    Qn, _ = np.linalg.qr(Nw)
    m_perp = (theta[0] * m_w) - Qn @ (Qn.T @ (theta[0] * m_w))
    return {
        "chi2": chi2,
        "alpha": float(theta[0]),
        "beta0": float(theta[1]),
        "beta1": float(theta[2]),
        "m_perp": m_perp,
        "Linv": Linv,
        "Qn": Qn,
    }


def compute_rg_from_coords(coords: Any, weights: Any) -> float:
    np = _np()
    w = np.asarray(weights, dtype=np.float64)
    W = float(np.sum(w))
    if W <= 0.0:
        return 0.0
    com = np.sum(coords * w[:, None], axis=0) / W
    sq = np.sum((coords - com[None, :]) ** 2, axis=1)
    return float(math.sqrt(max(0.0, float(np.sum(w * sq) / W))))
