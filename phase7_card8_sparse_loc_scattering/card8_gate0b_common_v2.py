#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Shared FP64 Math, SO(3) Geometry, Scattering Physics,
Exact Rational Closed-Interval Algebra, & Kernel Seccomp-BPF Isolation
(`card8_gate0b_common_v2.py`).

Pure zero-data mathematical primitives (zero real PDBs, zero sequences, zero network, zero GPU).
Strictly obeys PHASE7_CARD8_GATE0_PRELOCK_V1_0.md (220ebe67...) and Execution Annex v1.0 RC2.

Key v2 upgrades closing Codex #1 §373 and Codex #2 §211:
  1. Zero `assert` statements for security/validation checks (explicit runtime exceptions only).
  2. Exact `fractions.Fraction` rational closed-interval algebra for Gate 0B-3 universal
     quantification: exact endpoints + exact rational open-segment midpoints `(p_k + p_{k+1})/2`,
     completely closing the `1` vs `nextafter(1, +inf)` floating-point gap, with label-invariant
     geometry-derived tie-breaking + physical priority token.
  3. 3-column whitened nuisance projection `[Linv @ I_model, Linv @ 1, Linv @ q_work]` at
     interior `alpha > 1e-6`, switching cleanly to 2-column active-set background
     `[Linv @ 1, Linv @ q_work]` at active lower boundary `alpha == 1e-6`, while keeping 2-column
     background projection separate for remote pairwise alias `delta_pair`.
  4. Intrinsic body-local right-handed frame sub-bead expansion so heterogeneous forward
     scattering is strictly equivariant (< 1e-12) under common SE(3) transforms AND marker
     permutations.
  5. Canonical PCA body frames for rigid- and permutation-equivariant uninformed `S0` anchor
     and multi-start grids.
  6. Kernel `libseccomp.so.2` irreversible network-deny installation & local EPERM audit.

Note: NumPy is lazily imported ONLY inside SO(3)/Debye/GLS functions so Gate 0B-3
exact rational commit/decode workers execute in 100% pure Python stdlib (`numpy_loaded == False`).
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
# Locked Numeric Constants (Bound Verbatim to Execution Annex v1.0 RC2)
# ============================================================================

SCALE_L: float = 10.0
EPS_ORTHO: float = 1e-6
EPS_DET: float = 1e-6
FEAS_EPS: float = 1e-9                  # Strict zero-extra-tolerance feasibility epsilon
POS_TOL_T: float = 0.1 * SCALE_L        # 1.0
POS_TOL_DEG: float = 15.0
DUAL_SEP_T: float = 0.2 * SCALE_L       # 2.0
DUAL_SEP_DEG: float = 30.0

# Domain & draw box boundaries (explicitly separated per Annex §2–3)
OMEGA_L2_T_BOUND: float = 2.5 * SCALE_L     # 25.0 (continuous search domain Omega)
L1_DRAW_T_BOX: float = 2.0 * SCALE_L        # 20.0 (uniform box for ALL L1 library & true poses)
L2_2A_DRAW_T_BOX: float = 1.5 * SCALE_L     # 15.0 (analytical L2 2a true pose box)
L2_MAIN_DRAW_T_BOX: float = 1.0 * SCALE_L   # 10.0 (hetero L2 2-main & 2b true pose box)
G2_DRAW_T_BOX: float = 1.5 * SCALE_L        # 15.0 (uniform box for ALL G2 poses & distractors)

# Physically scaled dimensionless scattering q-grid: q * L in [0.4, 16.0]
Q_FULL_LIST: List[float] = [round(0.04 * (k + 1), 6) for k in range(40)]
Q_WORK_N: int = 28
Q_WORK_LIST: List[float] = Q_FULL_LIST[:Q_WORK_N]
Q_HOLD_LIST: List[float] = Q_FULL_LIST[Q_WORK_N:]
SUBBEAD_DELTA: float = 0.025 * SCALE_L  # 0.25
SIGMA_SUB_TRUE: float = 0.14
SIGMA_WORK_FF: float = 0.12
SCAT_RHO_AR1: float = 0.35
SCAT_REL_NOISE: float = 0.008
ALPHA_LOWER_BOUND: float = 1e-6
TAU_INFEAS_CHI2_DOF: float = 12.0
TAU_NEAR_DEG_SEP: float = 4.0
TAU_CHI2_GAP: float = 6.0
WEAK_SV_REL_TOL: float = 1e-4

# Gate 0B-3 exact rational bounded-error parameters
B_WORK_0B3_RAT: Fraction = Fraction(4, 5)       # 0.08 * L = 0.8 = 4/5
DELTA_FWD_0B3_RAT: Fraction = Fraction(1, 5)    # 0.02 * L = 0.2 = 1/5
B_MEAS_HETERO_0B3_RAT: Fraction = Fraction(3, 5)  # 0.06 * L = 0.6 = 3/5 (delta_fwd + b_meas == b_work!)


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
    """
    Install an irreversible kernel seccomp-BPF filter returning EPERM on all network
    socket/connect/send/io_uring syscalls for this process and all child processes.
    Zero `assert` statements: raises RuntimeError if installation fails.
    """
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
    """
    Verify locally (zero network traffic!) that kernel seccomp-BPF rejects AF_INET and
    AF_INET6 socket() syscalls with EPERM.
    """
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
      1. count
      2. kind_multiset
      3. bound_and_tol_multiset (values/upper_bounds/tols rounded to 1e-8)
      4. patch_size_multiset ((|P|, |R|) per restraint)
      5. p_degree_multiset & r_degree_multiset (bipartite constraint-graph degree sequences)
      6. incidence_pattern_multiset (sorted multiset of per-restraint incident vertex degree pairs)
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
    """Losslessly convert Fraction, int, decimal/rational str ('a/b' or '0.95'), or finite float -> Fraction."""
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


def float_to_quantized_rat(val: float, denom: int = 1_000_000) -> Fraction:
    """Deterministic exact rational representation on 10^-6 grid (exact decimal, zero float drift)."""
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


def intervals_overlap_closed_exact(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> bool:
    """Exact closed-interval overlap: max(a0, b0) <= min(a1, b1). Touching endpoints overlap!"""
    return max(a[0], b[0]) <= min(a[1], b[1])


def point_in_closed_interval_exact(y: Fraction, iv: Tuple[Fraction, Fraction]) -> bool:
    return iv[0] <= y <= iv[1]


def enumerate_interval_partition_exact(intervals: List[Tuple[Fraction, Fraction]]) -> List[Dict[str, Any]]:
    """
    EXACT rational partition of R induced by a finite list of closed intervals {[l_k, u_k]}:
      Let E = {p_0 < p_1 < ... < p_m} be all distinct interval endpoints.
      For every open segment (p_k, p_{k+1}), NO endpoint of any interval lies inside (p_k, p_{k+1}),
      so every membership indicator 1{y in [l_i, u_i]} is identically constant across the entire
      open segment (p_k, p_{k+1}), hence C_d(y) and exact_decoder_decision(C_d(y)) are constant
      on (p_k, p_{k+1}).
      Using exact `fractions.Fraction`, mid = (p_k + p_{k+1}) / 2 ALWAYS satisfies p_k < mid < p_{k+1}
      even for adjacent IEEE-754 floats such as 1.0 and math.nextafter(1.0, +inf)!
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
    """Exact C_d(y): sorted unique physical symmetry equivalence classes compatible with rational y."""
    classes = set()
    for cid, iv in cand_intervals.items():
        if point_in_closed_interval_exact(y, iv):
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
    cand_intervals: Dict[str, Tuple[Fraction, Fraction]],
    cand_to_class: Dict[str, str],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_allowed_iv: Tuple[Fraction, Fraction],
    world_neg_allowed_iv: Tuple[Fraction, Fraction],
) -> Dict[str, Any]:
    """
    Exact verifier-side universal quantification over ALL real y in world+ and world-
    allowed intervals via exact rational endpoint + open-segment-midpoint enumeration.
    """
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
    Purely blind, exact rational, 100% label-invariant geometric objective for a catalog probe d:
      1. w_max = max_{y in Union_c I(c, d)} |C_d(y)|            (minimize)
      2. n_isolated_classes = #{cls : union_{c in cls} I(c,d) disjoint from all other classes} (maximize)
      3. sorted_interclass_gaps_asc = sorted list of exact gaps across all distinct class pairs (lex-maximize)
      4. class_center_spread = max(class_mid) - min(class_mid)  (maximize)
    Completely invariant under candidate ID relabeling, class ID relabeling, and probe ID relabeling!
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

    # Group intervals by equivalence class (handles multi-candidate classes cleanly)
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
            # Minimum gap between any interval in c1 and any interval in c2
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
# Lazy-NumPy SO(3) Geometry, Canonical Frames, Symmetry, Restraints, & Scattering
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


def canonical_pca_frame(points: Any) -> Tuple[Any, Any]:
    """
    Rigid-body AND point-permutation equivariant canonical SO(3) frame (Q_frame, centroid):
      If points' = points[perm] @ Q^T + u with Q in SO(3), then:
        centroid' = Q @ centroid + u
        Q_frame'  = Q @ Q_frame   (columns are principal axes with third-moment sign disambiguation!)
    Falls back gracefully to identity if point cloud is degenerate/symmetric.
    """
    np = _np()
    pts = np.asarray(points, dtype=np.float64)
    c = np.mean(pts, axis=0)
    Xc = pts - c[None, :]
    cov = Xc.T @ Xc
    evals, evecs = np.linalg.eigh(cov)
    # Sort descending by eigenvalue
    order = np.argsort(evals)[::-1]
    V = evecs[:, order].copy()  # columns are v0, v1, v2
    # Disambiguate signs of v0, v1 strictly intrinsically via 3rd moment (and 5th moment fallback)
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
    # Enforce right-handed SO(3): v2 = v0 x v1
    V[:, 2] = np.cross(V[:, 0], V[:, 1])
    n2 = float(np.linalg.norm(V[:, 2]))
    if n2 < 1e-12:
        return np.eye(3, dtype=np.float64), c
    V[:, 2] /= n2
    return project_so3(V), c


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


def verify_physical_body_symmetry(
    coords: Any,
    R_sym: Any,
    t_sym: Any,
    marker_types: Optional[Sequence[Any]] = None,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """
    Physically verify that rigid symmetry op (R_sym, t_sym) maps every marker in `coords`
    to an identical-type marker in `coords` (bijective permutation with zero residual!).
    """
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


def check_analytical_restraint_contradiction(
    restraints: List[Dict[str, Any]],
    P: Any,
    R_local: Any,
) -> Optional[str]:
    """
    Analytically prove infeasibility without search when:
      1. Any upper bound is negative (< -1e-12);
      2. Two scalar restraints on the exact same (p_idx, r_idx) yield an empty distance interval;
      3. Two distance intervals from two anchors (a1, a2) to the SAME mobile point r_j violate
         the Euclidean triangle inequality ||a1 - a2|| > u1 + u2 or ||a1 - a2|| < max(0, l1 - u2, l2 - u1).
    Returns a non-empty proof code string if provably infeasible, else None.
    """
    np = _np()
    pair_bounds: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for r in restraints:
        kind = r["kind"]
        if kind in ("dist_exact", "half_sq_dist", "sq_dist", "dist_upper"):
            pi, rj = int(r["p_idx"]), int(r["r_idx"])
            if kind == "dist_exact":
                lo = max(0.0, float(r["value"]) - float(r["tol"]))
                hi = float(r["value"]) + float(r["tol"])
            elif kind == "half_sq_dist":
                v, tol = float(r["value"]), float(r["tol"])
                if v + tol < -1e-12:
                    return "PROVEN_NEGATIVE_HALF_SQ_DIST"
                lo = math.sqrt(max(0.0, 2.0 * (v - tol)))
                hi = math.sqrt(max(0.0, 2.0 * (v + tol)))
            elif kind == "sq_dist":
                v, tol = float(r["value"]), float(r["tol"])
                if v + tol < -1e-12:
                    return "PROVEN_NEGATIVE_SQ_DIST"
                lo = math.sqrt(max(0.0, v - tol))
                hi = math.sqrt(max(0.0, v + tol))
            else:
                lo = 0.0
                hi = float(r["upper_bound"]) + float(r.get("tol", 0.0))
            if hi < -1e-12 or lo > hi + 1e-12:
                return "PROVEN_EMPTY_SINGLE_INTERVAL"
            key = (pi, rj)
            if key in pair_bounds:
                cur_lo, cur_hi = pair_bounds[key]
                new_lo = max(cur_lo, lo)
                new_hi = min(cur_hi, hi)
                if new_lo > new_hi + 1e-12:
                    return "PROVEN_PAIRWISE_CONTRADICTION"
                pair_bounds[key] = (new_lo, new_hi)
            else:
                pair_bounds[key] = (lo, hi)
        elif kind == "air_patch":
            hi = float(r["upper_bound"]) + float(r.get("tol", 0.0))
            if hi < -1e-12:
                return "PROVEN_NEGATIVE_AIR_UPPER_BOUND"

    # Triangle inequality check across pairs sharing the same r_idx
    by_r: Dict[int, List[Tuple[int, float, float]]] = {}
    for (pi, rj), (lo, hi) in pair_bounds.items():
        by_r.setdefault(rj, []).append((pi, lo, hi))
    for rj, items in by_r.items():
        for i in range(len(items)):
            p1, l1, u1 = items[i]
            for j in range(i + 1, len(items)):
                p2, l2, u2 = items[j]
                dab = float(np.linalg.norm(P[p1] - P[p2]))
                if dab > u1 + u2 + 1e-9:
                    return "PROVEN_TRIANGLE_CONTRADICTION"
                if dab + 1e-9 < max(0.0, l1 - u2, l2 - u1):
                    return "PROVEN_TRIANGLE_CONTRADICTION"
    return None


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


def expand_body_subbeads_intrinsic(coords: Any, weights: Any, delta: float = SUBBEAD_DELTA) -> Tuple[Any, Any]:
    """
    Rigid-body & permutation equivariant tetrahedral 4-sub-bead expansion per bead:
    Builds the canonical right-handed SO(3) body frame `Q_body` directly from `coords`
    (via `canonical_pca_frame`), rotates the canonical tetrahedral offsets by `Q_body`,
    and attaches them to each bead.
    Under ANY common proper rigid transform `(Q, u)` AND point permutation `perm`:
      Q_body' = Q @ Q_body -> sub_coords' = Q @ sub_coords + u (equivariant to < 1e-13!).
    """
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
    rot_offsets = base_offsets @ Q_body.T  # (4, 3) rotated rigidly WITH the body!
    sub_c = (pts[:, None, :] + rot_offsets[None, :, :]).reshape(-1, 3)
    sub_w = np.repeat(w / 4.0, 4)
    return sub_c, sub_w


def expand_complex_subbeads_equivariant(
    P: Any,
    P_w: Any,
    R_local: Any,
    R_w: Any,
    R: Any,
    t: Any,
    delta: float = SUBBEAD_DELTA,
) -> Tuple[Any, Any]:
    """
    Expand P in P's own intrinsic rigid frame and R_local in R's own intrinsic rigid frame,
    then rigidly transform R's sub-beads by (R, t)!
    Guarantees exact SE(3) & permutation equivariance (< 1e-12) for the heterogeneous forward model.
    """
    np = _np()
    P_sub_c, P_sub_w = expand_body_subbeads_intrinsic(P, P_w, delta=delta)
    R_sub_loc_c, R_sub_w = expand_body_subbeads_intrinsic(R_local, R_w, delta=delta)
    R_sub_world_c = apply_pose(R_sub_loc_c, np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64))
    return np.vstack([P_sub_c, R_sub_world_c]), np.concatenate([P_sub_w, R_sub_w])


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


def _orthonormal_basis_svd(M: Any, rel_tol: float = 1e-12) -> Any:
    """Return an orthonormal column basis Q for col(M), safely handling rank-deficient matrices."""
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
    """
    Fit I_obs ≈ alpha * I_model + beta0 + beta1 * q under whitened covariance cov_work,
    enforcing alpha >= alpha_lb (1e-6).

    Returns BOTH:
      - `Qn_bg`  (2-col orthonormal basis of whitened background `[Linv@1, Linv@q]`):
                 used ONLY for remote pairwise alias separation
                 `delta_pair = ||P_{perp,bg} (alpha1 * m_w1 - alpha2 * m_w2)||_2`.
      - `Qn_jac` (3-col orthonormal basis of `[Linv@I_model, Linv@1, Linv@q]` at interior `alpha > alpha_lb`,
                 OR 2-col active-set background `[Linv@1, Linv@q]` at active lower bound `alpha == alpha_lb`):
                 used strictly for local weak-subspace Jacobian nuisance projection (Pre-Lock v1.0 §3.1)!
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
