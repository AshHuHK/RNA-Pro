#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Shared FP64 Math, SO(3) Geometry, Scattering Physics,
Exact Rational Closed-Interval Algebra, & Kernel Seccomp-BPF Isolation
(`card8_gate0b_common_v4.py`).

Pure zero-data mathematical primitives (zero real PDBs, zero sequences, zero network, zero GPU).
Strictly obeys PHASE7_CARD8_GATE0_PRELOCK_V1_0.md (220ebe67...) and Execution Annex v1.0 RC4.

Key v4 upgrades closing Codex #1 §377 and Codex #2 §215:
  1. Complete normative constant registry centralizing all execution constants (L1 hetero noise/tols,
     L2 main noise/tol, L1_1b/L2_2b contamination bounds, scattering nuisance draw ranges, sub-bead
     delta, form-factor widths, rational quantization denominator) bound verbatim to Annex RC4 §2.
  2. Preserves all v3 mathematical guarantees: SE(3)-equivariant Euclidean-ball Omega centered at c_P,
     unified FEAS_EPS tolerance widening before square roots, zero cid tie-breaking (priority_rank),
     pure-Python exact rational interval algebra, and irreversible libseccomp.so.2 network denial.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import math
import socket
import sys
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ============================================================================
# Locked Numeric Constants (Normative Parameter Registry Bound to Annex RC4 §2)
# ============================================================================

SCALE_L: float = 10.0
EPS_ORTHO: float = 1e-6
EPS_DET: float = 1e-6
FEAS_EPS: float = 1e-9                    # Strict zero-extra-tolerance feasibility epsilon
POS_TOL_T: float = 0.1 * SCALE_L          # 1.0
POS_TOL_DEG: float = 15.0
DUAL_SEP_T: float = 0.2 * SCALE_L         # 2.0
DUAL_SEP_DEG: float = 30.0

# Domain & draw bounds (explicitly separated per Annex RC4 §2-3)
OMEGA_L2_RADIUS: float = 3.0 * SCALE_L    # 30.0: SE(3)-equivariant ball ||t - c_P||_2 <= 3.0 L
L1_DRAW_T_BOX: float = 2.0 * SCALE_L      # 20.0: uniform draw box for ALL L1 poses
L2_2A_DRAW_T_BOX: float = 1.5 * SCALE_L   # 15.0: L2 analytical 2a true pose box (max ||t||=25.98 < 30)
L2_MAIN_DRAW_T_BOX: float = 1.0 * SCALE_L # 10.0: L2 main & 2b true pose box
G2_DRAW_T_BOX: float = 1.5 * SCALE_L      # 15.0: uniform draw box for ALL G2 poses & distractors

# Gate 0B-1 perturbation, tolerance, slack, & contamination bounds (Annex RC4 §2 / Codex #1 §377.4 #4)
L1_HETERO_MARKER_NOISE: float = 0.015 * SCALE_L   # 0.15
L1_HETERO_MEAS_NOISE: float = 0.02 * SCALE_L      # 0.20
L1_HETERO_EXACT_TOL: float = 0.08 * SCALE_L       # 0.80
L1_HETERO_UPPER_SLACK: float = 0.35 * SCALE_L     # 3.50
L1_HETERO_PATCH_SLACK: float = 0.30 * SCALE_L     # 3.00
L1_1B_CONTAM_MIN: float = 0.10 * SCALE_L          # 1.00
L1_1B_CONTAM_MAX: float = 0.50 * SCALE_L          # 5.00
L2_MAIN_MARKER_NOISE: float = 0.0012 * SCALE_L    # 0.012
L2_MAIN_MEAS_NOISE: float = 0.0012 * SCALE_L      # 0.012
L2_MAIN_EXACT_TOL: float = 0.008 * SCALE_L        # 0.080
L2_2B_MARKER_NOISE: float = 0.015 * SCALE_L       # 0.15
L2_2B_UPPER_SLACK: float = 0.35 * SCALE_L         # 3.50
L2_2B_PATCH_SLACK: float = 0.30 * SCALE_L         # 3.00
L2_2B_CONTAM_UPPER_MIN: float = 0.10 * SCALE_L    # 1.00
L2_2B_CONTAM_UPPER_MAX: float = 0.50 * SCALE_L    # 5.00
L2_2B_CONTAM_PATCH_MIN: float = 0.10 * SCALE_L    # 1.00
L2_2B_CONTAM_PATCH_MAX: float = 0.40 * SCALE_L    # 4.00

# Internal solver & generator constants (locked verbatim in Annex RC4 §2)
PHANTOM_GEN_MAX_ATTEMPTS: int = 500
LIB_GEN_MAX_ATTEMPTS: int = 50000
DECOY_GEN_MAX_ATTEMPTS: int = 256
L2_GRID_N_ROT: int = 48                   # 16 each of shifts (0, +0.35L*n_minor, -0.35L*n_minor)
L2_GRID_SHIFT_MAG: float = 0.35 * SCALE_L
L2_LM_STAGE1_ITERS: int = 50
L2_LM_STAGE2_POLISH_ITERS: int = 30
L2_NULL_LM_STAGE1_ITERS: int = 25
L2_NULL_LM_STAGE2_POLISH_ITERS: int = 20
L2_JAC_RANK_REL_TOL: float = 1e-5
L2_SLACK_PROBE_THRESHOLD: float = 0.05 * SCALE_L
L2_NULL_PROBE_MAGS: Tuple[float, ...] = (0.30 * SCALE_L, -0.30 * SCALE_L, 0.70 * SCALE_L, -0.70 * SCALE_L)
L2_NULL_PROBE_ROT_RAD: float = 0.75
L2_CLUSTER_MERGE_T: float = 0.08 * SCALE_L
L2_CLUSTER_MERGE_DEG: float = 10.0
L2_SIMPLEX_MIN_SM: float = 1.0 * SCALE_L
L2_SIMPLEX_MIN_S2: float = 0.35 * SCALE_L

# Physically scaled dimensionless scattering q-grid: q * L in [0.4, 16.0]
Q_FULL_LIST: List[float] = [round(0.04 * (k + 1), 6) for k in range(40)]
Q_WORK_N: int = 28
Q_WORK_LIST: List[float] = Q_FULL_LIST[:Q_WORK_N]
Q_HOLD_LIST: List[float] = Q_FULL_LIST[Q_WORK_N:]
SUBBEAD_DELTA: float = 0.025 * SCALE_L    # 0.25 (intrinsic body-frame local 4-sub-bead radius)
SIGMA_SUB_TRUE: float = 0.14              # True hetero sub-bead Gaussian form-factor width
SIGMA_WORK_FF: float = 0.12               # Coarse working-model bead form-factor width
SCAT_ALPHA_MIN: float = 0.85
SCAT_ALPHA_MAX: float = 1.15
SCAT_BETA0_FRAC_MAX: float = 0.005        # Drawn uniformly from [-0.005, +0.005] * I_clean(q_0)
SCAT_BETA1_FRAC_MAX: float = 0.005        # Drawn uniformly from [-0.005, +0.005] * I_clean(q_0)
SCAT_RHO_AR1: float = 0.35
SCAT_REL_NOISE: float = 0.008
ALPHA_LOWER_BOUND: float = 1e-6
TAU_INFEAS_CHI2_DOF: float = 12.0
TAU_NEAR_DEG_SEP: float = 4.0
TAU_CHI2_GAP: float = 6.0
WEAK_SV_REL_TOL: float = 1e-4

# Gate 0B-2 scrambled control matching bounds (locked in Annex RC4 §4)
SCRAM_SMOOTH_RATIO_MIN: float = 0.50
SCRAM_SMOOTH_RATIO_MAX: float = 2.00
SCRAM_COV_RATIO_MIN: float = 0.75
SCRAM_COV_RATIO_MAX: float = 1.35

# Gate 0B-3 exact rational bounded-error & quantization parameters (Annex RC4 §2 & §5)
RAT_QUANT_DENOM: int = 1_000_000                  # Quantization denominator for float_to_quantized_rat
B_WORK_0B3_RAT: Fraction = Fraction(4, 5)         # 0.08 * L = 0.8 = 4/5
DELTA_FWD_0B3_RAT: Fraction = Fraction(1, 5)      # 0.02 * L = 0.2 = 1/5
B_MEAS_HETERO_0B3_RAT: Fraction = Fraction(3, 5)  # 0.06 * L = 0.6 = 3/5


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
# Kernel Seccomp-BPF Network Deny (Irreversible Process-Tree Inheritance)
# ============================================================================

SECCOMP_DENIED_SYSCALLS: Tuple[str, ...] = (
    "socket",
    "connect",
    "sendto",
    "sendmsg",
    "sendmmsg",
    "io_uring_setup",
)


def install_seccomp_network_deny() -> Dict[str, Any]:
    """Install irreversible kernel seccomp-BPF network deny filter (zero asserts)."""
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None

    SCMP_ACT_ALLOW = 0x7FFF0000
    SCMP_ACT_ERRNO_EPERM = 0x00050000 | int(errno.EPERM)

    ctx = lib.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:
        raise RuntimeError("ERR_SECCOMP_INIT_FAILED")
    resolved: Dict[str, int] = {}
    try:
        for name in SECCOMP_DENIED_SYSCALLS:
            nr = int(lib.seccomp_syscall_resolve_name(name.encode("ascii")))
            if nr < 0:
                raise RuntimeError(f"ERR_SECCOMP_SYSCALL_UNRESOLVED:{name}")
            rc = int(lib.seccomp_rule_add(ctx, SCMP_ACT_ERRNO_EPERM, nr, 0))
            if rc != 0:
                raise RuntimeError(f"ERR_SECCOMP_RULE_ADD_FAILED:{name}:rc={rc}")
            resolved[name] = nr
        rc_load = int(lib.seccomp_load(ctx))
        if rc_load != 0:
            raise RuntimeError(f"ERR_SECCOMP_LOAD_FAILED:rc={rc_load}")
    finally:
        lib.seccomp_release(ctx)

    return {"seccomp_installed": True, "denied_syscalls": resolved}


def verify_seccomp_network_blocked() -> Dict[str, Any]:
    """Verify locally (zero network traffic) that AF_INET & AF_INET6 socket() return EPERM."""
    results: Dict[str, Any] = {}
    for label, fam in (("af_inet", socket.AF_INET), ("af_inet6", socket.AF_INET6)):
        blocked = False
        err_no: Optional[int] = None
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.close()
        except OSError as exc:
            err_no = exc.errno
            blocked = (exc.errno == errno.EPERM)
        results[label] = {"blocked_eperm": blocked, "errno": err_no}
    results["all_blocked_eperm"] = bool(results["af_inet"]["blocked_eperm"] and results["af_inet6"]["blocked_eperm"])
    return results


# ============================================================================
# Pure-Python Deterministic JSON, SHA-256, & Strict Finite / No-Duplicate I/O
# ============================================================================

def check_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"ERR_NONFINITE_FLOAT at {path}: {obj}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            check_all_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_all_finite(v, f"{path}.{k}")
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
    check_all_finite(obj)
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
    check_all_finite(obj)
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


def restraint_matched_six_properties(restraints: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract the 6 matched structural invariants of a restraint set (Pre-Lock v1.0 §2.3):
      1. count, 2. kinds, 3. bounds/tols, 4. patch_sizes, 5. bipartite degree multisets,
      6. bipartite incidence pattern multiset.
    (Note: structural matching proves combinatorial isomorphism, NOT equal geometric feasibility!)
    """
    kinds = sorted(str(r["kind"]) for r in restraints)
    bounds_tols = sorted(
        (
            str(r["kind"]),
            round(float(r["value"]), 8) if "value" in r else None,
            round(float(r["upper_bound"]), 8) if "upper_bound" in r else None,
            round(float(r.get("tol", 0.0)), 8),
        )
        for r in restraints
    )
    patch_sizes = []
    p_deg: Dict[int, int] = {}
    r_deg: Dict[int, int] = {}
    edge_sets = []
    for r in restraints:
        ps = [int(r["p_idx"])] if "p_idx" in r else sorted(int(i) for i in r["p_indices"])
        rs = [int(r["r_idx"])] if "r_idx" in r else sorted(int(j) for j in r["r_indices"])
        patch_sizes.append((len(ps), len(rs)))
        for p in ps:
            p_deg[p] = p_deg.get(p, 0) + 1
        for rv in rs:
            r_deg[rv] = r_deg.get(rv, 0) + 1
        edge_sets.append((str(r["kind"]), ps, rs))
    patch_sizes.sort()
    inc_sig = sorted(
        (k, tuple(sorted(p_deg[p] for p in ps)), tuple(sorted(r_deg[rv] for rv in rs)))
        for k, ps, rs in edge_sets
    )
    return {
        "count": len(restraints),
        "kinds": kinds,
        "bounds_tols": bounds_tols,
        "patch_sizes": patch_sizes,
        "p_degree_multiset": sorted(p_deg.values()),
        "r_degree_multiset": sorted(r_deg.values()),
        "incidence_pattern": inc_sig,
    }


# ============================================================================
# Pure-Python EXACT Rational Closed-Interval Algebra for Gate 0B-3
# ============================================================================

RatLike = Union[Fraction, int, float, str]


def to_fraction(x: RatLike) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, bool):
        raise TypeError("ERR_BOOL_NOT_FRACTION")
    if isinstance(x, int):
        return Fraction(x, 1)
    if isinstance(x, str):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"ERR_NONFINITE_FRACTION_FLOAT:{x}")
        return Fraction(x)
    raise TypeError(f"ERR_UNSUPPORTED_FRACTION_TYPE:{type(x).__name__}")


def rat_to_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def float_to_quantized_rat(val: float, denom: int = RAT_QUANT_DENOM) -> Fraction:
    if not math.isfinite(val):
        raise ValueError(f"ERR_NONFINITE_VAL:{val}")
    return Fraction(int(round(val * denom)), denom)


def parse_rat_interval(iv: Sequence[RatLike]) -> Tuple[Fraction, Fraction]:
    if len(iv) != 2:
        raise ValueError(f"ERR_BAD_INTERVAL_LEN:{len(iv)}")
    lo = to_fraction(iv[0])
    hi = to_fraction(iv[1])
    if lo > hi:
        raise ValueError(f"ERR_INVERTED_INTERVAL:{lo}>{hi}")
    return (lo, hi)


def point_in_closed_interval_exact(y: Fraction, iv: Tuple[Fraction, Fraction]) -> bool:
    return iv[0] <= y <= iv[1]


def enumerate_interval_partition_exact(intervals: List[Tuple[Fraction, Fraction]]) -> List[Dict[str, Any]]:
    """
    EXACT rational partition of the bounded union support [p_0, p_m] induced by finite closed
    intervals {[l_k, u_k]} with sorted distinct endpoints p_0 < p_1 < ... < p_m.
    On every open segment (p_k, p_{k+1}), no endpoint lies inside, so C_d(y) and the exact
    compatible-set decoder are identically constant. On the two outer rays (-inf, p_0) and
    (p_m, +inf), C_d(y) == empty set identically and the shared decoder uniformly returns
    REFUSED_INFEASIBLE. Using `fractions.Fraction`, mid = (p_k + p_{k+1}) / 2 ALWAYS satisfies
    p_k < mid < p_{k+1} even for adjacent IEEE-754 floats (1.0 and math.nextafter(1.0, +inf)).
    """
    pts = sorted({x for iv in intervals for x in (iv[0], iv[1])})
    out: List[Dict[str, Any]] = []
    for idx, p in enumerate(pts):
        out.append({"y": p, "y_rat": rat_to_str(p), "kind": "endpoint"})
        if idx + 1 < len(pts):
            p_next = pts[idx + 1]
            mid = (p + p_next) / 2
            if not (p < mid < p_next):
                raise RuntimeError(f"ERR_EXACT_RATIONAL_MIDPOINT_INVARIANT:{p},{mid},{p_next}")
            out.append({
                "y": mid,
                "y_rat": rat_to_str(mid),
                "kind": "open_segment_mid",
                "seg_rat": [rat_to_str(p), rat_to_str(p_next)],
            })
    return out


def compatible_classes_for_y_exact(
    cand_intervals: Dict[str, Tuple[Fraction, Fraction]],
    cand_to_class: Dict[str, str],
    y: Fraction,
) -> List[str]:
    classes = set()
    for cid, iv in cand_intervals.items():
        if point_in_closed_interval_exact(y, iv):
            classes.add(cand_to_class[cid])
    return sorted(classes)


def exact_decoder_decision(compat_classes: List[str]) -> Dict[str, Any]:
    n = len(compat_classes)
    if n == 0:
        return {"status": "REFUSED_INFEASIBLE", "selected_class": None, "compatible_classes": []}
    if n == 1:
        return {"status": "UNIQUE_CLASS", "selected_class": compat_classes[0], "compatible_classes": list(compat_classes)}
    return {"status": "AMBIGUOUS_MULTI_CLASS", "selected_class": None, "compatible_classes": list(compat_classes)}


def exact_universal_robust_check_for_probe(
    cand_intervals: Dict[str, Tuple[Fraction, Fraction]],
    cand_to_class: Dict[str, str],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_allowed_iv: Tuple[Fraction, Fraction],
    world_neg_allowed_iv: Tuple[Fraction, Fraction],
) -> Dict[str, Any]:
    all_ivs = list(cand_intervals.values()) + [world_pos_allowed_iv, world_neg_allowed_iv]
    test_pts = enumerate_interval_partition_exact(all_ivs)

    def _eval_world(w_class: str, w_iv: Tuple[Fraction, Fraction]) -> Tuple[int, List[Dict[str, Any]]]:
        checked = []
        ok_all = 1
        for tp in test_pts:
            y = tp["y"]
            if point_in_closed_interval_exact(y, w_iv):
                cc = compatible_classes_for_y_exact(cand_intervals, cand_to_class, y)
                dec = exact_decoder_decision(cc)
                ok = int(dec["status"] == "UNIQUE_CLASS" and dec["selected_class"] == w_class)
                if ok == 0:
                    ok_all = 0
                checked.append({"y_rat": tp["y_rat"], "kind": tp["kind"], "compat_classes": cc, "ok": ok})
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


def worst_case_surviving_classes_blind_exact(
    cand_intervals: Dict[str, Tuple[Fraction, Fraction]],
    cand_to_class: Dict[str, str],
) -> Dict[str, Any]:
    """
    Purely blind, exact rational, 100% label-invariant geometric objective for catalog probe d:
      w_max(d) = max_{y in Union_c I(c, d)} |C_d(y)|
    """
    all_ivs = list(cand_intervals.values())
    if not all_ivs:
        return {
            "w_max": 999999,
            "n_isolated_classes": 0,
            "min_gap": Fraction(-10**9, 1),
            "sorted_gaps_asc": (),
            "center_spread": Fraction(0, 1),
        }

    test_pts = enumerate_interval_partition_exact(all_ivs)
    w_max = 0
    for tp in test_pts:
        cc = compatible_classes_for_y_exact(cand_intervals, cand_to_class, tp["y"])
        if len(cc) > w_max:
            w_max = len(cc)

    by_class: Dict[str, List[Tuple[Fraction, Fraction]]] = {}
    for cid, iv in cand_intervals.items():
        cls = cand_to_class[cid]
        by_class.setdefault(cls, []).append(iv)

    cls_keys = sorted(by_class.keys())
    pair_gaps: List[Fraction] = []
    isolated_count = 0
    class_mids: List[Fraction] = []

    for cls in cls_keys:
        ivs_c = by_class[cls]
        lo_c = min(iv[0] for iv in ivs_c)
        hi_c = max(iv[1] for iv in ivs_c)
        class_mids.append((lo_c + hi_c) / 2)

    for i, c1 in enumerate(cls_keys):
        is_iso = True
        for j, c2 in enumerate(cls_keys):
            if i == j:
                continue
            g_ij = min(max(b[0] - a[1], a[0] - b[1]) for a in by_class[c1] for b in by_class[c2])
            if g_ij <= 0:
                is_iso = False
            if j > i:
                pair_gaps.append(g_ij)
        if is_iso and len(cls_keys) > 1:
            isolated_count += 1

    pair_gaps.sort()
    min_gap = pair_gaps[0] if pair_gaps else Fraction(0, 1)
    spread = (max(class_mids) - min(class_mids)) if class_mids else Fraction(0, 1)
    return {
        "w_max": w_max,
        "n_isolated_classes": isolated_count,
        "min_gap": min_gap,
        "sorted_gaps_asc": tuple(pair_gaps),
        "center_spread": spread,
    }


# ============================================================================
# Lazy-NumPy SO(3) Geometry, SE(3)-Equivariant Ball Omega, Frames, & Scattering
# ============================================================================

def validate_so3(R: Any, eps_ortho: float = EPS_ORTHO, eps_det: float = EPS_DET) -> Dict[str, Any]:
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
    np = _np()
    M = np.asarray(M, dtype=np.float64)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def project_into_omega_ball(t: Any, center: Any, radius: float) -> Any:
    """
    100% SE(3)-equivariant Euclidean ball projection: ||t - center||_2 <= radius!
    Under any common rigid transform (Q, u): center' = Q center + u, t' = Q t + u ->
    ||t' - center'||_2 == ||t - center||_2 identically for ALL (Q, u) in SO(3) x R^3!
    """
    np = _np()
    t_arr = np.asarray(t, dtype=np.float64)
    c_arr = np.asarray(center, dtype=np.float64)
    diff = t_arr - c_arr
    norm = float(np.linalg.norm(diff))
    if norm <= radius:
        return t_arr
    return c_arr + diff * (radius / norm)


def in_omega_ball(t: Any, center: Any, radius: float, eps: float = 1e-6) -> bool:
    np = _np()
    return float(np.linalg.norm(np.asarray(t, dtype=np.float64) - np.asarray(center, dtype=np.float64))) <= radius + eps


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


def canonical_pca_frame(points: Any) -> Tuple[Any, Any]:
    np = _np()
    pts = np.asarray(points, dtype=np.float64)
    c = np.mean(pts, axis=0)
    Xc = pts - c[None, :]
    cov = Xc.T @ Xc
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    V = evecs[:, order].copy()
    for k in (0, 1):
        proj = Xc @ V[:, k]
        m3 = float(np.sum(proj ** 3))
        if abs(m3) > 1e-12:
            if m3 < 0.0:
                V[:, k] *= -1.0
        else:
            m5 = float(np.sum(proj ** 5))
            if m5 < -1e-12:
                V[:, k] *= -1.0
    V[:, 2] = np.cross(V[:, 0], V[:, 1])
    n2 = float(np.linalg.norm(V[:, 2]))
    if n2 < 1e-12:
        return np.eye(3, dtype=np.float64), c
    V[:, 2] /= n2
    return project_so3(V), c


def apply_pose(points: Any, R: Any, t: Any) -> Any:
    return (points @ R.T) + t[None, :]


def compose_rigid(Q: Any, u: Any, R: Any, t: Any) -> Tuple[Any, Any]:
    return project_so3(Q @ R), (Q @ t + u)


def invert_common_rigid(Q: Any, u: Any, R: Any, t: Any) -> Tuple[Any, Any]:
    Qt = Q.T
    return project_so3(Qt @ R), (Qt @ (t - u))


def apply_symmetry_to_pose(R: Any, t: Any, sym_op: Dict[str, Any]) -> Tuple[Any, Any]:
    np = _np()
    Rf = np.asarray(sym_op.get("R_fix", np.eye(3)), dtype=np.float64)
    tf = np.asarray(sym_op.get("t_fix", np.zeros(3)), dtype=np.float64)
    Rm = np.asarray(sym_op.get("R_mob", np.eye(3)), dtype=np.float64)
    tm = np.asarray(sym_op.get("t_mob", np.zeros(3)), dtype=np.float64)
    return project_so3(Rf @ R @ Rm), (Rf @ (t + R @ tm) + tf)


def verify_physical_body_symmetry(
    coords: Any,
    R_sym: Any,
    t_sym: Any,
    marker_types: Optional[Sequence[Any]] = None,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    np = _np()
    pts = np.asarray(coords, dtype=np.float64)
    mapped = apply_pose(pts, np.asarray(R_sym, dtype=np.float64), np.asarray(t_sym, dtype=np.float64))
    n = pts.shape[0]
    types = list(marker_types) if marker_types is not None else [0] * n
    used = set()
    max_err = 0.0
    perm_map: List[int] = []
    for i in range(n):
        best_j = -1
        best_d = float("inf")
        for j in range(n):
            if j in used or types[j] != types[i]:
                continue
            d = float(np.linalg.norm(mapped[i] - pts[j]))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j < 0 or best_d > tol:
            return {"is_physical_symmetry": False, "max_err": best_d, "perm": None}
        used.add(best_j)
        perm_map.append(best_j)
        max_err = max(max_err, best_d)
    return {"is_physical_symmetry": True, "max_err": max_err, "perm": perm_map}


def same_transform_pose_match(
    R_hat: Any,
    t_hat: Any,
    R_ref: Any,
    t_ref: Any,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
    tol_t: float = POS_TOL_T,
    tol_deg: float = POS_TOL_DEG,
) -> Dict[str, Any]:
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


def check_analytical_restraint_contradiction(
    restraints: List[Dict[str, Any]],
    P: Any,
    R_local: Any,
    feas_eps: float = FEAS_EPS,
) -> Optional[str]:
    """
    Analytically prove infeasibility on the EXACT SAME widened acceptance set (tol + feas_eps
    in each restraint's native physical units BEFORE taking square roots!), closing Codex #1 §375.3 #3:
    No restraint set that admits a pose with max_viol <= feas_eps can EVER trigger a false contradiction!
    """
    np = _np()
    guard = 1e-12
    pair_bounds: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for r in restraints:
        kind = r["kind"]
        if kind in ("dist_exact", "half_sq_dist", "sq_dist", "dist_upper"):
            pi, rj = int(r["p_idx"]), int(r["r_idx"])
            if kind == "dist_exact":
                v, tol = float(r["value"]), float(r["tol"])
                lo = max(0.0, v - tol - feas_eps)
                hi = v + tol + feas_eps
            elif kind == "half_sq_dist":
                v, tol = float(r["value"]), float(r["tol"])
                if v + tol + feas_eps < -guard:
                    return "PROVEN_NEGATIVE_HALF_SQ_DIST"
                lo = math.sqrt(max(0.0, 2.0 * (v - tol - feas_eps)))
                hi = math.sqrt(max(0.0, 2.0 * (v + tol + feas_eps)))
            elif kind == "sq_dist":
                v, tol = float(r["value"]), float(r["tol"])
                if v + tol + feas_eps < -guard:
                    return "PROVEN_NEGATIVE_SQ_DIST"
                lo = math.sqrt(max(0.0, v - tol - feas_eps))
                hi = math.sqrt(max(0.0, v + tol + feas_eps))
            else:
                lo = 0.0
                hi = float(r["upper_bound"]) + float(r.get("tol", 0.0)) + feas_eps
            if hi < -guard or lo > hi + guard:
                return "PROVEN_EMPTY_SINGLE_INTERVAL"
            key = (pi, rj)
            if key in pair_bounds:
                cur_lo, cur_hi = pair_bounds[key]
                new_lo = max(cur_lo, lo)
                new_hi = min(cur_hi, hi)
                if new_lo > new_hi + guard:
                    return "PROVEN_PAIRWISE_CONTRADICTION"
                pair_bounds[key] = (new_lo, new_hi)
            else:
                pair_bounds[key] = (lo, hi)
        elif kind == "air_patch":
            hi = float(r["upper_bound"]) + float(r.get("tol", 0.0)) + feas_eps
            if hi < -guard:
                return "PROVEN_NEGATIVE_AIR_UPPER_BOUND"

    by_r: Dict[int, List[Tuple[int, float, float]]] = {}
    for (pi, rj), (lo, hi) in pair_bounds.items():
        by_r.setdefault(rj, []).append((pi, lo, hi))
    for rj, items in by_r.items():
        for i in range(len(items)):
            p1, l1, u1 = items[i]
            for j in range(i + 1, len(items)):
                p2, l2, u2 = items[j]
                dab = float(np.linalg.norm(P[p1] - P[p2]))
                if dab > u1 + u2 + guard:
                    return "PROVEN_TRIANGLE_CONTRADICTION"
                if dab + guard < max(0.0, l1 - u2, l2 - u1):
                    return "PROVEN_TRIANGLE_CONTRADICTION"
    return None


def debye_scattering(coords: Any, weights: Any, q_grid: Any, sigma_ff: float) -> Any:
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


def expand_body_subbeads_intrinsic(coords: Any, weights: Any, delta: float = SUBBEAD_DELTA) -> Tuple[Any, Any]:
    np = _np()
    pts = np.asarray(coords, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    Q_body, _ = canonical_pca_frame(pts)
    base_offsets = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) * (delta / math.sqrt(3.0))
    rot_offsets = base_offsets @ Q_body.T
    sub_c = (pts[:, None, :] + rot_offsets[None, :, :]).reshape(-1, 3)
    sub_w = np.repeat(w / 4.0, 4)
    return sub_c, sub_w


def expand_complex_subbeads_equivariant(
    P: Any, P_w: Any, R_local: Any, R_w: Any, R: Any, t: Any, delta: float = SUBBEAD_DELTA
) -> Tuple[Any, Any]:
    np = _np()
    P_sub_c, P_sub_w = expand_body_subbeads_intrinsic(P, P_w, delta=delta)
    R_sub_loc_c, R_sub_w = expand_body_subbeads_intrinsic(R_local, R_w, delta=delta)
    R_sub_world_c = apply_pose(R_sub_loc_c, np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64))
    return np.vstack([P_sub_c, R_sub_world_c]), np.concatenate([P_sub_w, R_sub_w])


def build_ar1_cov(I_ref: Any, rel_sigma: float = SCAT_REL_NOISE, rho: float = SCAT_RHO_AR1) -> Any:
    np = _np()
    I_ref = np.asarray(I_ref, dtype=np.float64)
    n = I_ref.shape[0]
    floor = max(1e-4 * float(np.max(np.abs(I_ref))), 1e-6)
    sig = np.maximum(rel_sigma * np.abs(I_ref), floor)
    idx = np.arange(n)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    return corr * np.outer(sig, sig)


def _orthonormal_basis_svd(M: Any, rel_tol: float = 1e-12) -> Any:
    np = _np()
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    if len(S) == 0 or float(S[0]) <= 0.0:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    r = int(np.sum(S > rel_tol * float(S[0])))
    return U[:, :r]


def whitened_nuisance_fit(
    I_obs: Any,
    I_model: Any,
    q_grid: Any,
    cov_work: Any,
    alpha_lb: float = ALPHA_LOWER_BOUND,
) -> Dict[str, Any]:
    np = _np()
    L_chol = np.linalg.cholesky(cov_work)
    Linv = np.linalg.inv(L_chol)
    y_w = Linv @ I_obs
    m_w = Linv @ I_model
    N_mat = np.column_stack([np.ones_like(q_grid), q_grid])
    Nw = Linv @ N_mat
    X = np.column_stack([m_w, Nw])
    theta, _, _, _ = np.linalg.lstsq(X, y_w, rcond=None)
    if float(theta[0]) <= alpha_lb:
        alpha = alpha_lb
        beta, _, _, _ = np.linalg.lstsq(Nw, y_w - alpha * m_w, rcond=None)
        theta = np.array([alpha, float(beta[0]), float(beta[1])], dtype=np.float64)
        active_set = "alpha_lower_bound_2col"
        Qn_bg = _orthonormal_basis_svd(Nw)
        Qn_jac = Qn_bg
    else:
        active_set = "interior_3col"
        Qn_bg = _orthonormal_basis_svd(Nw)
        Qn_jac = _orthonormal_basis_svd(X)

    resid = y_w - X @ theta
    chi2 = float(np.dot(resid, resid))
    scaled_mw = float(theta[0]) * m_w
    m_perp_bg = scaled_mw - Qn_bg @ (Qn_bg.T @ scaled_mw)
    return {
        "chi2": chi2,
        "alpha": float(theta[0]),
        "beta0": float(theta[1]),
        "beta1": float(theta[2]),
        "active_set": active_set,
        "nuisance_dim": int(Qn_jac.shape[1]),
        "m_perp_bg": m_perp_bg,
        "Linv": Linv,
        "Qn_bg": Qn_bg,
        "Qn_jac": Qn_jac,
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
