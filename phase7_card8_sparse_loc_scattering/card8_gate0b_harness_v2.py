#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Sealed Generator, Independent Verifier, and Isolated
Subprocess Orchestrator for Zero-Data Gate 0B-1 / 0B-2 / 0B-3 (`card8_gate0b_harness_v2.py`).

STRICT GOVERNANCE (Closing 100% of Codex #1 §373 and Codex #2 §211):
  - Bound to frozen PHASE7_CARD8_GATE0_PRELOCK_V1_0.md (220ebe67...) and Execution Annex v1.0 RC2.
  - Invoked strictly through the trusted outer offline controller (`run_card8_gate0b_controller_v2.py`)
    which installs kernel seccomp-BPF network denial, verifies the pinned SHA-256 manifest, enforces
    root sealed-vault vs nobody worker separation, and persists pre-execution O_CREAT|O_EXCL single-
    consumption locking for official_sealed runs.
  - Zero `assert` statements for security/gate checks; immediate hard stop on Section 1 failure
    (never proceeding to Gates 0B-1/2/3).
  - 100% single-problem-per-arm / single-branch OS-level nobody subprocess isolation with shuffled
    invocation order (zero cross-problem batching, zero batch-size/order leakage).
  - Complete auditable per-book and per-problem JSON receipt schema enabling full independent
    reconstruction of every denominator, attempt, rejection reason, paired comparison, budget,
    and hard-stop counter.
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
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card8_gate0b_common_v2 import (  # noqa: E402
    B_MEAS_HETERO_0B3_RAT,
    B_WORK_0B3_RAT,
    DELTA_FWD_0B3_RAT,
    DUAL_SEP_DEG,
    DUAL_SEP_T,
    EPS_DET,
    EPS_ORTHO,
    FEAS_EPS,
    G2_DRAW_T_BOX,
    L1_DRAW_T_BOX,
    L2_2A_DRAW_T_BOX,
    L2_MAIN_DRAW_T_BOX,
    OMEGA_L2_T_BOUND,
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
    compatible_classes_for_y_exact,
    compose_rigid,
    compute_rg_from_coords,
    debye_scattering,
    derive_seed,
    enumerate_interval_partition_exact,
    evaluate_restraint_value,
    exact_decoder_decision,
    exact_universal_robust_check_for_probe,
    expand_complex_subbeads_equivariant,
    float_to_quantized_rat,
    invert_common_rigid,
    load_json_strict_no_dup,
    parse_rat_interval,
    point_in_closed_interval_exact,
    poses_disjoint_under_symmetry,
    project_so3,
    random_so3,
    rat_to_str,
    restraint_matched_six_properties,
    restraint_violation,
    rot_angle_deg,
    same_transform_pose_match,
    sha256_canonical,
    sha256_file,
    to_fraction,
    validate_so3,
    verify_physical_body_symmetry,
    verify_seccomp_network_blocked,
    whitened_nuisance_fit,
    worst_case_surviving_classes_blind_exact,
)

PRELOCK_MD = THIS_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"
PRELOCK_SHA = "220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c"
WORKER_PY = THIS_DIR / "card8_gate0b_worker_v2.py"
COMMON_PY = THIS_DIR / "card8_gate0b_common_v2.py"
CONTROLLER_PY = THIS_DIR / "run_card8_gate0b_controller_v2.py"

DEV_SEED_NAMESPACE = "CARD8_GATE0B_DEV_UT_NAMESPACE_V2_0"
OFFICIAL_SEED_NAMESPACE = "CARD8_GATE0B_OFFICIAL_SEALED_NAMESPACE_V2_0"

PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

# Pre-locked generation attempt caps (exhaustion fails the affected book/gate cleanly!)
MAX_ATTEMPTS_PER_PROBLEM_L1: int = 2000
MAX_ATTEMPTS_PER_PROBLEM_L2: int = 2000
MAX_ATTEMPTS_PER_PROBLEM_G2: int = 2000
MAX_ATTEMPTS_PER_PROBLEM_G3: int = 4000


class HardStopError(RuntimeError):
    """Structured immediate hard-stop exception (never stripped by -O)."""

    def __init__(self, code: str, detail: Dict[str, Any]):
        super().__init__(f"HARD_STOP:{code}")
        self.code = code
        self.detail = detail


# Global per-run worker audit tracker
class WorkerAuditTracker:
    def __init__(self) -> None:
        self.n_calls: int = 0
        self.n_0b3_pure_stdlib_calls: int = 0
        self.all_nobody_ok: bool = True
        self.all_flags_ok: bool = True
        self.all_seccomp_ok: bool = True
        self.all_0b3_zero_numpy: bool = True
        self.all_digest_verified: bool = True


_WORKER_AUDIT = WorkerAuditTracker()


# ============================================================================
# Isolated Unprivileged Single-Task Worker Subprocess Invocation
# ============================================================================

def invoke_blind_worker(pkt: Dict[str, Any], *, py_exe: str = PROTENIX_PY) -> Dict[str, Any]:
    """
    Spawn ONE fresh isolated blind worker subprocess with strictly whitelisted input JSON.
    If caller is root (uid 0), drops privileges cleanly to nobody (65534:65534, groups=[]).
    If caller is already nobody (65534:65534), enforces uid/euid/gid/egid == 65534 and groups == [].
    Verifies inherited kernel seccomp-BPF network deny, flags, threads, CUDA="", and digest on EVERY call!
    """
    caller_uid = os.geteuid()
    drop_to_nobody = (caller_uid == 0)
    if not drop_to_nobody:
        if (os.getuid(), os.geteuid(), os.getgid(), os.getegid()) != (65534, 65534, 65534, 65534) or os.getgroups() != []:
            raise HardStopError(
                "ERR_BAD_CALLER_IDENTITY",
                {"uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "egid": os.getegid(), "groups": os.getgroups()},
            )

    in_bytes = canonical_json_bytes(pkt)
    in_sha = sha256_canonical(pkt)

    priv_root = Path(tempfile.mkdtemp(prefix="c8_g0b2_wrk_"))
    try:
        priv_home = priv_root / "home"
        priv_tmp = priv_root / "tmp"
        priv_cwd = priv_root / "cwd"
        for d in (priv_home, priv_tmp, priv_cwd):
            d.mkdir(mode=0o700)
        in_json = priv_root / "blind_in.json"
        out_json = priv_root / "blind_out.json"
        in_json.write_bytes(in_bytes)
        os.chmod(in_json, 0o444)

        if drop_to_nobody:
            os.chmod(priv_root, 0o755)
            for d in (priv_home, priv_tmp, priv_cwd):
                os.chown(d, 65534, 65534)
            os.chown(priv_root, 65534, 65534)
            os.chmod(priv_root, 0o700)

        # Note: -I ignores PYTHON* env vars, so PYTHONHASHSEED is NOT claimed as a determinism mechanism!
        env = {
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": str(priv_home),
            "TMPDIR": str(priv_tmp),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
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
            raise HardStopError("ERR_WORKER_NONZERO_EXIT", {"rc": proc.returncode, "stderr": proc.stderr[-800:]})

        res = load_json_strict_no_dup(out_json.read_bytes())
        rea = res["runtime_env_audit"]
        nobody_ok = (
            (rea["uid"], rea["euid"], rea["gid"], rea["egid"]) == (65534, 65534, 65534, 65534)
            and rea["groups"] == []
        )
        flags_ok = (
            bool(rea["sys_flags_isolated"])
            and bool(rea["sys_flags_dont_write_bytecode"])
            and rea["cuda_visible_devices"] == ""
            and all(rea["thread_env"].get(k) == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
        )
        seccomp_ok = bool(rea.get("seccomp_network_blocked", {}).get("all_blocked_eperm", False))
        recomp_sha = sha256_canonical(res["deterministic_result"])
        digest_ok = (recomp_sha == res["det_result_sha256"])

        _WORKER_AUDIT.n_calls += 1
        _WORKER_AUDIT.all_nobody_ok = _WORKER_AUDIT.all_nobody_ok and nobody_ok
        _WORKER_AUDIT.all_flags_ok = _WORKER_AUDIT.all_flags_ok and flags_ok
        _WORKER_AUDIT.all_seccomp_ok = _WORKER_AUDIT.all_seccomp_ok and seccomp_ok
        _WORKER_AUDIT.all_digest_verified = _WORKER_AUDIT.all_digest_verified and digest_ok

        is_0b3 = pkt.get("task") in ("gate0b3_commit", "gate0b3_decode")
        if is_0b3:
            _WORKER_AUDIT.n_0b3_pure_stdlib_calls += 1
            if bool(rea["numpy_loaded"]):
                _WORKER_AUDIT.all_0b3_zero_numpy = False
                raise HardStopError("ERR_0B3_NUMPY_LOADED", {"rea": rea})

        if not (nobody_ok and flags_ok and seccomp_ok and digest_ok):
            raise HardStopError(
                "ERR_WORKER_ENV_OR_SECCOMP_AUDIT_FAIL",
                {"nobody_ok": nobody_ok, "flags_ok": flags_ok, "seccomp_ok": seccomp_ok, "digest_ok": digest_ok, "rea": rea},
            )

        res["input_sha256"] = in_sha
        return res
    finally:
        shutil.rmtree(priv_root, ignore_errors=True)


def _run_shuffled_isolated_tasks(
    rng: np.random.Generator,
    task_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Invoke each task in `task_map` in a SEPARATE fresh isolated nobody subprocess,
    in a pre-locked random shuffled order (preventing book/arm/index ordering cues!).
    Maps every result back to its sealed key via the exact inverse permutation.
    """
    keys = sorted(task_map.keys())
    perm = rng.permutation(len(keys))
    out: Dict[str, Dict[str, Any]] = {}
    for p_idx in perm:
        k = keys[int(p_idx)]
        out[k] = invoke_blind_worker(task_map[k])
    return out


# ============================================================================
# Strict Blind Packet Serializers (Enforcing Hidden-State Firewall)
# ============================================================================

def _serialize_0b1_l1_blind(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task": "gate0b1_layer1",
        "P_coords": rec["P"].tolist(),
        "R_local_coords": rec["R_loc"].tolist(),
        "scale_L": SCALE_L,
        "candidates": rec["candidates"],
        "restraints": rec["restraints"],
    }


def _serialize_0b1_l2_blind(rec: Dict[str, Any]) -> Dict[str, Any]:
    pkt: Dict[str, Any] = {
        "task": "gate0b1_layer2",
        "P_coords": rec["P"].tolist(),
        "R_local_coords": rec["R_loc"].tolist(),
        "scale_L": SCALE_L,
        "domain_t_bound": float(rec.get("domain_t_bound", OMEGA_L2_T_BOUND)),
        "restraints": rec["restraints"],
    }
    if "sym_ops" in rec and rec["sym_ops"] is not None:
        pkt["sym_ops"] = rec["sym_ops"]
    return pkt


def _serialize_0b2_blind(rec: Dict[str, Any], *, include_scattering: bool = True) -> Dict[str, Any]:
    return {
        "task": "gate0b2_scat",
        "P_coords": rec["P"].tolist(),
        "P_weights": rec["P_w"].tolist(),
        "R_local_coords": rec["R_loc"].tolist(),
        "R_weights": rec["R_w"].tolist(),
        "scale_L": SCALE_L,
        "candidates": rec["candidates"],
        "loc_restraints": rec["loc_restraints"],
        "q_work": Q_WORK.tolist(),
        "I_work": rec["I_full"][:Q_WORK_N].tolist() if include_scattering else None,
        "cov_work": rec["cov_work"].tolist() if include_scattering else None,
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    }


def _serialize_0b3_commit_blind(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task": "gate0b3_commit",
        "compat_candidates": rec["compat_candidates"],
        "catalog": rec["blind_catalog"],
    }


# ============================================================================
# Shared Phantom, Library-First Uniform Generator, Decoy & Paired-Stat Helpers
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
                # Ensure distinct singular values & non-zero 3rd moment for generic PCA frame uniqueness
                if (float(s[0]) - float(s[1])) > 0.02 * L and (float(s[1]) - float(s[2])) > 0.02 * L:
                    return pts
        raise RuntimeError("ERR_PHANTOM_GEN_FAILED")

    P = _sample(n_p, 0.8 * L, 0.15 * L, 0.25 * L)
    R_loc = _sample(n_r, 0.6 * L, 0.15 * L, 0.20 * L)
    return P, R_loc


def gen_uniform_candidate_library_first(
    rng: np.random.Generator,
    M: int,
    *,
    L: float = SCALE_L,
    t_box: float = L1_DRAW_T_BOX,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], int, np.ndarray, np.ndarray, str]:
    """
    Pre-Lock v1.0 §2.2 & Codex #1 §373.2 #1:
    Lock the M-candidate library FIRST by sampling ALL M poses from the IDENTICAL
    uniform distribution Haar(SO(3)) x U[-t_box, +t_box]^3 (disjoint >0.25L or >35 deg),
    randomly relabel cid & equiv_class, and THEN sample the hidden true index uniformly
    from {0..M-1}! Zero coordinate-box distribution cue!
    """
    raw: List[Tuple[np.ndarray, np.ndarray]] = []
    attempts = 0
    while len(raw) < M:
        attempts += 1
        if attempts > 50000:
            raise RuntimeError("ERR_UNIFORM_LIB_GEN_EXHAUSTED")
        Rc = random_so3(rng)
        tc = rng.uniform(-t_box, t_box, size=3)
        ok = True
        for Re, te in raw:
            if not poses_disjoint_under_symmetry(Rc, tc, Re, te, sym_ops=sym_ops, sep_t=0.25 * L, sep_deg=35.0):
                ok = False
                break
        if ok:
            raw.append((Rc, tc))

    perm = rng.permutation(M)
    cls_perm = rng.permutation(M)
    blind_cands: List[Dict[str, Any]] = []
    for new_i, old_i in enumerate(perm):
        Rc, tc = raw[int(old_i)]
        blind_cands.append({
            "cid": f"cand_{new_i:02d}",
            "equiv_class": f"EC_{int(cls_perm[int(old_i)]):03d}",
            "R": Rc.tolist(),
            "t": tc.tolist(),
        })

    true_idx = int(rng.integers(0, M))
    c_true = blind_cands[true_idx]
    return blind_cands, true_idx, np.asarray(c_true["R"], dtype=np.float64), np.asarray(c_true["t"], dtype=np.float64), str(c_true["equiv_class"])


def gen_disjoint_candidate_library_with_forced(
    rng: np.random.Generator,
    M: int,
    forced_entries: List[Tuple[np.ndarray, np.ndarray, str]],
    *,
    L: float = SCALE_L,
    t_box: float = G2_DRAW_T_BOX,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
    avoid_pose: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Build an M-candidate library containing specified forced pose/class entries (e.g. counterexamples,
    weak-loc ambiguity sets) plus uniform distractors from the SAME `t_box`, then randomly permute
    and relabel cid & equiv_class.
    """
    raw: List[Tuple[np.ndarray, np.ndarray, str]] = [
        (project_so3(Rf), np.asarray(tf, dtype=np.float64), str(clsf)) for Rf, tf, clsf in forced_entries
    ]
    next_cls_idx = len(raw) + 1
    attempts = 0
    while len(raw) < M:
        attempts += 1
        if attempts > 50000:
            raise RuntimeError("ERR_FORCED_LIB_GEN_EXHAUSTED")
        Rc = random_so3(rng)
        tc = rng.uniform(-t_box, t_box, size=3)
        ok = True
        for Re, te, _ in raw:
            if not poses_disjoint_under_symmetry(Rc, tc, Re, te, sym_ops=sym_ops, sep_t=0.25 * L, sep_deg=35.0):
                ok = False
                break
        if ok and avoid_pose is not None:
            if not poses_disjoint_under_symmetry(Rc, tc, avoid_pose[0], avoid_pose[1], sym_ops=sym_ops, sep_t=0.25 * L, sep_deg=35.0):
                ok = False
        if ok:
            raw.append((Rc, tc, f"cls_d_{next_cls_idx:03d}"))
            next_cls_idx += 1

    perm = rng.permutation(len(raw))
    unique_cls = sorted({x[2] for x in raw})
    cls_perm = rng.permutation(len(unique_cls))
    cls_map = {unique_cls[i]: f"EC_{int(cls_perm[i]):03d}" for i in range(len(unique_cls))}

    blind_cands: List[Dict[str, Any]] = []
    for new_i, old_i in enumerate(perm):
        Rc, tc, old_cls = raw[int(old_i)]
        blind_cands.append({
            "cid": f"cand_{new_i:02d}",
            "equiv_class": cls_map[old_cls],
            "R": Rc.tolist(),
            "t": tc.tolist(),
        })
    return blind_cands, cls_map


def build_non_identity_decoy_restraints(
    rng: np.random.Generator,
    restraints: List[Dict[str, Any]],
    n_p: int,
    n_r: int,
) -> Dict[str, Any]:
    """
    Working-side matched non-identity decoy restraint generator (Pre-Lock v1.0 §2.3):
    Samples random bijections (p_perm, r_perm) on marker indices (preserving all 6 structural
    properties isomorphically: count, kinds, widths/tols/bounds, patch sizes, marginal degrees,
    and bipartite constraint-graph incidence!), verifying canonical_restraint_signature changes.
    NEVER uses hidden truth and NEVER filters accidental hits!
    Returns {'legal': bool, 'decoy': list|None, 'six_props_matched': bool, 'orig_sig': str, 'decoy_sig': str|None}.
    """
    if not restraints:
        return {"legal": False, "decoy": None, "six_props_matched": False, "orig_sig": None, "decoy_sig": None}
    orig_sig = canonical_restraint_signature(restraints)
    orig_props = restraint_matched_six_properties(restraints)
    for _ in range(256):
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
        # Randomly shuffle restraint order too
        order = rng.permutation(len(cand))
        cand_shuf = [cand[int(o)] for o in order]
        decoy_sig = canonical_restraint_signature(cand_shuf)
        if decoy_sig != orig_sig:
            decoy_props = restraint_matched_six_properties(cand_shuf)
            matched = (decoy_props == orig_props)
            if not matched:
                raise HardStopError("ERR_DECOY_SIX_PROPS_MISMATCH", {"orig": orig_props, "decoy": decoy_props})
            return {
                "legal": True,
                "decoy": cand_shuf,
                "six_props_matched": True,
                "orig_sig": orig_sig,
                "decoy_sig": decoy_sig,
            }
    return {"legal": False, "decoy": None, "six_props_matched": False, "orig_sig": orig_sig, "decoy_sig": None}


def _paired_comparison_stats(hits_a: Sequence[Optional[int]], hits_b: Sequence[Optional[int]]) -> Dict[str, Any]:
    if len(hits_a) != len(hits_b):
        raise ValueError("ERR_PAIRED_LEN_MISMATCH")
    wins = losses = ties = uncomp = 0
    for a, b in zip(hits_a, hits_b):
        if a is None or b is None:
            uncomp += 1
        elif a > b:
            wins += 1
        elif a < b:
            losses += 1
        else:
            ties += 1
    return {
        "n_total": len(hits_a),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "uncomparable": uncomp,
        "net": (wins - losses) if uncomp == 0 else None,
        "net_undefined_reason": ("UNCOMPARABLE_ITEMS_PRESENT" if uncomp > 0 else None),
    }


def build_coplanar_oxy_counterexample(h: float = 0.4 * SCALE_L, L: float = SCALE_L) -> Dict[str, Any]:
    """Codex #1 §362.2 Local Full-Rank Coplanar Double-Solution Counterexample (6 half-sq distances)."""
    if not (h > 0.1 * L):
        raise ValueError(f"ERR_OXY_H_TOO_SMALL:{h}")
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
    if abs(det_pos + expected_mag) >= 1e-6 * expected_mag or abs(det_neg - expected_mag) >= 1e-6 * expected_mag:
        raise RuntimeError(f"ERR_OXY_DET_MISMATCH:{det_pos},{det_neg},{expected_mag}")

    restraints = []
    for r_i, p_i in pairs:
        val_p = evaluate_restraint_value({"kind": "half_sq_dist", "p_idx": p_i, "r_idx": r_i}, P, R_loc, R_id, t_pos)
        val_n = evaluate_restraint_value({"kind": "half_sq_dist", "p_idx": p_i, "r_idx": r_i}, P, R_loc, R_id, t_neg)
        if abs(val_p - val_n) >= 1e-12:
            raise RuntimeError("ERR_OXY_DIST_ASYMMETRY")
        restraints.append({"kind": "half_sq_dist", "p_idx": p_i, "r_idx": r_i, "value": val_p, "tol": 1e-4 * L * L})

    mob_p = apply_pose(R_loc, R_id, t_pos)
    mob_n = apply_pose(R_loc, R_id, t_neg)
    d9_p = np.linalg.norm(P[:, None, :] - mob_p[None, :, :], axis=-1)
    d9_n = np.linalg.norm(P[:, None, :] - mob_n[None, :, :], axis=-1)
    if float(np.max(np.abs(d9_p - d9_n))) >= 1e-12:
        raise RuntimeError("ERR_OXY_9DIST_ASYMMETRY")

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


def build_physical_c2_symmetry_fixture(L: float = SCALE_L) -> Dict[str, Any]:
    """
    Constructs a genuinely physical C2-symmetric mobile body (`R_dup_local` invariant under 180 deg
    z-rotation `R_c2`, explicitly verified via `verify_physical_body_symmetry`) for BOTH Layer 1 &
    Layer 2 Family 3a (single physical symmetry class -> UNIQUE_POSE) and Family 3b (identical
    geometry with distinct asymmetric marker types -> 2 disjoint non-equivalent classes -> AMBIGUOUS).
    """
    R_c2 = axis_angle_to_so3([0.0, 0.0, 1.0], math.pi)
    P_dup = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.6 * L],
        [0.7 * L, 0.0, 0.2 * L],
        [0.0, 0.7 * L, -0.3 * L],
    ], dtype=np.float64)
    R_dup_local = np.array([
        [0.4 * L, 0.0, 0.0],
        [-0.4 * L, 0.0, 0.0],
        [0.0, 0.0, 0.5 * L],
        [0.0, 0.0, -0.5 * L],
    ], dtype=np.float64)
    t_dup = np.array([0.0, 0.0, 0.3 * L], dtype=np.float64)

    # Physical verification: identical marker types [A, A, B, C] -> R_c2 permutes 0<->1, fixes 2, 3!
    phys_3a = verify_physical_body_symmetry(R_dup_local, R_c2, np.zeros(3), marker_types=["A", "A", "B", "C"])
    # Asymmetric marker types [A0, A1, B, C] -> R_c2 is NOT a physical symmetry!
    phys_3b = verify_physical_body_symmetry(R_dup_local, R_c2, np.zeros(3), marker_types=["A0", "A1", "B", "C"])
    if not (phys_3a["is_physical_symmetry"] and not phys_3b["is_physical_symmetry"]):
        raise RuntimeError(f"ERR_C2_FIXTURE_VERIF:{phys_3a},{phys_3b}")

    rests_dup = []
    for pi in range(4):
        for rj in (2, 3):
            v = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_dup, R_dup_local, np.eye(3), t_dup)
            rests_dup.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": v, "tol": 1e-3 * L})
    d_air = evaluate_restraint_value({"kind": "air_patch", "p_indices": [2], "r_indices": [0, 1]}, P_dup, R_dup_local, np.eye(3), t_dup)
    rests_dup.append({"kind": "air_patch", "p_indices": [2], "r_indices": [0, 1], "upper_bound": d_air + 1e-3 * L, "tol": 0.0})

    sym_ops_c2 = [{"name": "identity"}, {"name": "C2_z", "R_mob": R_c2.tolist(), "t_mob": [0.0, 0.0, 0.0]}]
    return {
        "P": P_dup,
        "R_local": R_dup_local,
        "R_id": np.eye(3, dtype=np.float64),
        "R_c2": R_c2,
        "t_dup": t_dup,
        "restraints": rests_dup,
        "sym_ops_c2": sym_ops_c2,
        "phys_3a_verif": phys_3a,
        "phys_3b_verif": phys_3b,
    }


def _simulate_hetero_scattering_signal_and_obs(
    rng: np.random.Generator,
    P: np.ndarray,
    P_w: np.ndarray,
    R_loc: np.ndarray,
    R_w: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    *,
    alpha: Optional[float] = None,
    b0_frac: Optional[float] = None,
    b1_frac: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Generate equivariant 4-sub-bead heterogeneous Debye signal (noise-free) AND single realized
    AR(1) correlated noisy observation on Q_FULL.
    """
    sub_c, sub_w = expand_complex_subbeads_equivariant(P, P_w, R_loc, R_w, R, t, delta=SUBBEAD_DELTA)
    I_clean = debye_scattering(sub_c, sub_w, Q_FULL, sigma_ff=SIGMA_SUB_TRUE)
    a_val = float(alpha if alpha is not None else rng.uniform(0.85, 1.15))
    b0 = float((b0_frac if b0_frac is not None else rng.uniform(-0.005, 0.005)) * I_clean[0])
    b1 = float((b1_frac if b1_frac is not None else rng.uniform(-0.005, 0.005)) * I_clean[0])
    I_sig = a_val * I_clean + b0 + b1 * Q_FULL
    cov_true_full = build_ar1_cov(I_clean, rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
    L_c = np.linalg.cholesky(cov_true_full)
    noise = L_c @ rng.normal(size=Q_FULL.shape[0])
    I_obs = I_sig + noise
    cov_work_obs = build_ar1_cov(I_obs[:Q_WORK_N], rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
    return {
        "I_clean": I_clean,
        "I_sig": I_sig,
        "I_obs": I_obs,
        "cov_true_work": cov_true_full[:Q_WORK_N, :Q_WORK_N],
        "cov_work_obs": cov_work_obs,
        "alpha": a_val,
        "b0": b0,
        "b1": b1,
    }


# ============================================================================
# Section 1: Comprehensive Isolation, Non-Leakage, Equivariance & Seccomp Suite
# ============================================================================

def run_section1_isolation_suite(
    ns: str,
    *,
    sealed_vault_sentinel: Optional[Path] = None,
    inject_fault: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(derive_seed(ns, "sec1", "master_v2"))
    checks: Dict[str, Any] = {}

    # 1. SO(3) strict checks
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
    checks["so3_validation"]["pass"] = all(checks["so3_validation"].values()) and (not inject_fault)

    # 2. Byte-exact hidden-truth replacement: Gate 0B-1 Layer 1
    P, R_loc = gen_nondegenerate_phantom(rng)
    cands, _, R_t1, t_t1, t_cls1 = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
    rests_l1 = [
        {"kind": "dist_exact", "p_idx": i, "r_idx": i, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": i, "r_idx": i}, P, R_loc, R_t1, t_t1), "tol": 0.05 * SCALE_L}
        for i in range(6)
    ]
    s1a = {"P": P, "R_loc": R_loc, "candidates": cands, "restraints": list(rests_l1), "hidden_R": R_t1, "hidden_t": t_t1, "hidden_cls": t_cls1}
    s1b = {"P": P, "R_loc": R_loc, "candidates": cands, "restraints": list(rests_l1), "hidden_R": random_so3(rng), "hidden_t": np.array([99.0, -88.0, 77.0]), "hidden_cls": "MUTATED"}
    p1a, p1b = _serialize_0b1_l1_blind(s1a), _serialize_0b1_l1_blind(s1b)
    o1a, o1b = invoke_blind_worker(p1a), invoke_blind_worker(p1b)
    checks["byte_exact_hidden_truth_0b1_layer1"] = {
        "input_bytes_identical": canonical_json_bytes(p1a) == canonical_json_bytes(p1b),
        "output_sha_identical": o1a["det_result_sha256"] == o1b["det_result_sha256"],
        "trajectory_digest_identical": o1a["deterministic_result"]["trajectory_digest"] == o1b["deterministic_result"]["trajectory_digest"],
        "pass": (
            canonical_json_bytes(p1a) == canonical_json_bytes(p1b)
            and o1a["det_result_sha256"] == o1b["det_result_sha256"]
            and o1a["deterministic_result"]["trajectory_digest"] == o1b["deterministic_result"]["trajectory_digest"]
        ),
    }

    # 3. Byte-exact hidden-truth replacement: Gate 0B-1 Layer 2 (NEW in v2!)
    rests_12 = [
        {"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t1, t_t1), "tol": 1e-4 * SCALE_L}
        for pi in range(4) for rj in range(3)
    ]
    s1l2a = {"P": P, "R_loc": R_loc, "restraints": rests_12, "domain_t_bound": 4.0 * SCALE_L, "hidden_R": R_t1, "hidden_t": t_t1}
    s1l2b = {"P": P, "R_loc": R_loc, "restraints": rests_12, "domain_t_bound": 4.0 * SCALE_L, "hidden_R": random_so3(rng), "hidden_t": np.array([-42.0, 17.0, 61.0])}
    p1l2a, p1l2b = _serialize_0b1_l2_blind(s1l2a), _serialize_0b1_l2_blind(s1l2b)
    o1l2a, o1l2b = invoke_blind_worker(p1l2a), invoke_blind_worker(p1l2b)
    checks["byte_exact_hidden_truth_0b1_layer2"] = {
        "input_bytes_identical": canonical_json_bytes(p1l2a) == canonical_json_bytes(p1l2b),
        "output_sha_identical": o1l2a["det_result_sha256"] == o1l2b["det_result_sha256"],
        "trajectory_digest_identical": o1l2a["deterministic_result"]["trajectory_digest"] == o1l2b["deterministic_result"]["trajectory_digest"],
        "pass": (
            canonical_json_bytes(p1l2a) == canonical_json_bytes(p1l2b)
            and o1l2a["det_result_sha256"] == o1l2b["det_result_sha256"]
            and o1l2a["deterministic_result"]["trajectory_digest"] == o1l2b["deterministic_result"]["trajectory_digest"]
        ),
    }

    # 4. Byte-exact held-out q_hold replacement: Gate 0B-2
    P_w = np.ones(P.shape[0], dtype=np.float64)
    R_w = np.ones(R_loc.shape[0], dtype=np.float64)
    sim2 = _simulate_hetero_scattering_signal_and_obs(rng, P, P_w, R_loc, R_w, R_t1, t_t1)
    I_full_a = sim2["I_obs"].copy()
    I_full_b = sim2["I_obs"].copy()
    I_full_b[Q_WORK_N:] = -9999.0 * I_full_b[Q_WORK_N:] + 12345.0
    s2a = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": list(rests_l1[:2]), "I_full": I_full_a, "cov_work": sim2["cov_work_obs"], "hidden_cls": t_cls1}
    s2b = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": list(rests_l1[:2]), "I_full": I_full_b, "cov_work": sim2["cov_work_obs"], "hidden_cls": "MUTATED"}
    p2a, p2b = _serialize_0b2_blind(s2a, include_scattering=True), _serialize_0b2_blind(s2b, include_scattering=True)
    o2a, o2b = invoke_blind_worker(p2a), invoke_blind_worker(p2b)
    checks["byte_exact_qhold_isolation_0b2"] = {
        "input_bytes_identical": canonical_json_bytes(p2a) == canonical_json_bytes(p2b),
        "output_sha_identical": o2a["det_result_sha256"] == o2b["det_result_sha256"],
        "trajectory_digest_identical": o2a["deterministic_result"]["trajectory_digest"] == o2b["deterministic_result"]["trajectory_digest"],
        "pass": (
            canonical_json_bytes(p2a) == canonical_json_bytes(p2b)
            and o2a["det_result_sha256"] == o2b["det_result_sha256"]
            and o2a["deterministic_result"]["trajectory_digest"] == o2b["deterministic_result"]["trajectory_digest"]
        ),
    }

    # 5. Byte-exact Gate 0B-3 pre-commit & post-commit + pure stdlib (zero NumPy)
    compat_c3 = [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}]
    cat_3 = [
        {"probe_id": "probe_00", "priority_rank": 0, "cand_intervals": {"cand_00": ["1/1", "2/1"], "cand_01": ["1/1", "2/1"]}},
        {"probe_id": "probe_01", "priority_rank": 1, "cand_intervals": {"cand_00": ["1/1", "2/1"], "cand_01": ["5/1", "6/1"]}},
    ]
    s3a = {"compat_candidates": compat_c3, "blind_catalog": cat_3, "hidden_world": "POS", "unchosen_y": "6/5"}
    s3b = {"compat_candidates": compat_c3, "blind_catalog": cat_3, "hidden_world": "NEG", "unchosen_y": "999/1"}
    p3a, p3b = _serialize_0b3_commit_blind(s3a), _serialize_0b3_commit_blind(s3b)
    c3a, c3b = invoke_blind_worker(p3a), invoke_blind_worker(p3b)
    fs3 = c3a["deterministic_result"]["frozen_state"]
    p3d = {"task": "gate0b3_decode", "frozen_state": fs3, "y_obs": "3/2"}
    d3a, d3b = invoke_blind_worker(p3d), invoke_blind_worker(p3d)
    pure_stdlib = (not c3a["runtime_env_audit"]["numpy_loaded"]) and (not d3a["runtime_env_audit"]["numpy_loaded"])
    checks["byte_exact_0b3_commit_and_decode"] = {
        "input_bytes_identical": canonical_json_bytes(p3a) == canonical_json_bytes(p3b),
        "commit_sha_identical": c3a["det_result_sha256"] == c3b["det_result_sha256"],
        "trajectory_digest_identical": c3a["deterministic_result"]["trajectory_digest"] == c3b["deterministic_result"]["trajectory_digest"],
        "decode_sha_identical": d3a["det_result_sha256"] == d3b["det_result_sha256"],
        "pure_stdlib_zero_numpy": pure_stdlib,
        "pass": (
            canonical_json_bytes(p3a) == canonical_json_bytes(p3b)
            and c3a["det_result_sha256"] == c3b["det_result_sha256"]
            and c3a["deterministic_result"]["trajectory_digest"] == c3b["deterministic_result"]["trajectory_digest"]
            and d3a["det_result_sha256"] == d3b["det_result_sha256"]
            and pure_stdlib
        ),
    }

    # 6. Full SE(3) + Marker/Candidate/Class Relabeling Equivariance on Gate 0B-1 Layer 1 & Layer 2 (BOTH S_loc AND S0!)
    Q = random_so3(rng)
    u = rng.uniform(-1.2 * SCALE_L, 1.2 * SCALE_L, size=3)
    p_perm = rng.permutation(P.shape[0])
    r_perm = rng.permutation(R_loc.shape[0])
    inv_p = {int(p_perm[i]): i for i in range(P.shape[0])}
    inv_r = {int(r_perm[j]): j for j in range(R_loc.shape[0])}
    P_tr = apply_pose(P[p_perm], Q, u)
    R_loc_tr = R_loc[r_perm]

    cand_perm = rng.permutation(len(cands))
    cls_list = sorted({c["equiv_class"] for c in cands})
    cls_relabel_perm = rng.permutation(len(cls_list))
    cls_relabel_map = {cls_list[i]: f"EC_R_{int(cls_relabel_perm[i]):03d}" for i in range(len(cls_list))}
    cands_tr = []
    for new_i, old_i in enumerate(cand_perm):
        c = cands[int(old_i)]
        Rc_tr, tc_tr = compose_rigid(Q, u, np.asarray(c["R"]), np.asarray(c["t"]))
        cands_tr.append({"cid": f"cand_r_{new_i:02d}", "equiv_class": cls_relabel_map[c["equiv_class"]], "R": Rc_tr.tolist(), "t": tc_tr.tolist()})

    rests_l1_tr = [dict(r, p_idx=inv_p[r["p_idx"]], r_idx=inv_r[r["r_idx"]]) for r in rests_l1]
    rests_12_tr = [dict(r, p_idx=inv_p[r["p_idx"]], r_idx=inv_r[r["r_idx"]]) for r in rests_12]

    l1_loc_a = o1a["deterministic_result"]
    l1_loc_b = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "candidates": cands_tr, "restraints": rests_l1_tr})["deterministic_result"]
    R_l1b, t_l1b = invert_common_rigid(Q, u, np.asarray(l1_loc_b["R"]), np.asarray(l1_loc_b["t"]))
    l1_loc_tdiff, l1_loc_rdiff = float(np.linalg.norm(t_l1b - np.asarray(l1_loc_a["t"]))), rot_angle_deg(R_l1b, np.asarray(l1_loc_a["R"]))

    l1_s0_a = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": None})["deterministic_result"]
    l1_s0_b = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "candidates": cands_tr, "restraints": None})["deterministic_result"]
    R_l1s0b, t_l1s0b = invert_common_rigid(Q, u, np.asarray(l1_s0_b["R"]), np.asarray(l1_s0_b["t"]))
    l1_s0_tdiff, l1_s0_rdiff = float(np.linalg.norm(t_l1s0b - np.asarray(l1_s0_a["t"]))), rot_angle_deg(R_l1s0b, np.asarray(l1_s0_a["R"]))

    l2_loc_a = o1l2a["deterministic_result"]
    l2_loc_b = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "domain_t_bound": 4.0 * SCALE_L, "restraints": rests_12_tr})["deterministic_result"]
    R_l2b, t_l2b = invert_common_rigid(Q, u, np.asarray(l2_loc_b["R"]), np.asarray(l2_loc_b["t"]))
    l2_loc_tdiff, l2_loc_rdiff = float(np.linalg.norm(t_l2b - np.asarray(l2_loc_a["t"]))), rot_angle_deg(R_l2b, np.asarray(l2_loc_a["R"]))

    l2_s0_a = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_t_bound": 5.0 * SCALE_L, "restraints": None})["deterministic_result"]
    l2_s0_b = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "domain_t_bound": 5.0 * SCALE_L, "restraints": None})["deterministic_result"]
    R_l2s0b, t_l2s0b = invert_common_rigid(Q, u, np.asarray(l2_s0_b["R"]), np.asarray(l2_s0_b["t"]))
    l2_s0_tdiff, l2_s0_rdiff = float(np.linalg.norm(t_l2s0b - np.asarray(l2_s0_a["t"]))), rot_angle_deg(R_l2s0b, np.asarray(l2_s0_a["R"]))

    checks["equivariance_0b1_l1_and_l2"] = {
        "l1_loc_class_equiv": cls_relabel_map[l1_loc_a["selected_class"]] == l1_loc_b["selected_class"],
        "l1_loc_t_diff": l1_loc_tdiff,
        "l1_loc_rot_diff_deg": l1_loc_rdiff,
        "l1_s0_class_equiv": cls_relabel_map[l1_s0_a["selected_class"]] == l1_s0_b["selected_class"],
        "l1_s0_t_diff": l1_s0_tdiff,
        "l1_s0_rot_diff_deg": l1_s0_rdiff,
        "l2_loc_t_diff": l2_loc_tdiff,
        "l2_loc_rot_diff_deg": l2_loc_rdiff,
        "l2_s0_t_diff": l2_s0_tdiff,
        "l2_s0_rot_diff_deg": l2_s0_rdiff,
        "pass": (
            cls_relabel_map[l1_loc_a["selected_class"]] == l1_loc_b["selected_class"]
            and l1_loc_tdiff <= 1e-3 and l1_loc_rdiff <= 0.05
            and cls_relabel_map[l1_s0_a["selected_class"]] == l1_s0_b["selected_class"]
            and l1_s0_tdiff <= 1e-3 and l1_s0_rdiff <= 0.05
            and l2_loc_a["status"] == "UNIQUE_POSE" and l2_loc_b["status"] == "UNIQUE_POSE"
            and l2_loc_tdiff <= 1e-3 and l2_loc_rdiff <= 0.05
            and l2_s0_tdiff <= 1e-3 and l2_s0_rdiff <= 0.05
        ),
    }

    # 7. Gate 0B-2 Equivariance: BOTH Heterogeneous Forward Sub-Beads AND Coarse Worker Fitter! (NEW in v2!)
    R_t1_tr, t_t1_tr = compose_rigid(Q, u, R_t1, t_t1)
    sub_c1, sub_w1 = expand_complex_subbeads_equivariant(P, P_w, R_loc, R_w, R_t1, t_t1)
    sub_c2, sub_w2 = expand_complex_subbeads_equivariant(P_tr, P_w[p_perm], R_loc_tr, R_w[r_perm], R_t1_tr, t_t1_tr)
    I_het_1 = debye_scattering(sub_c1, sub_w1, Q_FULL, SIGMA_SUB_TRUE)
    I_het_2 = debye_scattering(sub_c2, sub_w2, Q_FULL, SIGMA_SUB_TRUE)
    het_max_diff = float(np.max(np.abs(I_het_1 - I_het_2)))

    I_crs_1 = debye_scattering(np.vstack([P, apply_pose(R_loc, R_t1, t_t1)]), np.concatenate([P_w, R_w]), Q_FULL, SIGMA_WORK_FF)
    I_crs_2 = debye_scattering(np.vstack([P_tr, apply_pose(R_loc_tr, R_t1_tr, t_t1_tr)]), np.concatenate([P_w[p_perm], R_w[r_perm]]), Q_FULL, SIGMA_WORK_FF)
    crs_max_diff = float(np.max(np.abs(I_crs_1 - I_crs_2)))

    g2_tr_res = invoke_blind_worker({
        "task": "gate0b2_scat",
        "P_coords": P_tr.tolist(),
        "P_weights": P_w[p_perm].tolist(),
        "R_local_coords": R_loc_tr.tolist(),
        "R_weights": R_w[r_perm].tolist(),
        "scale_L": SCALE_L,
        "candidates": cands_tr,
        "loc_restraints": rests_l1_tr[:2],
        "q_work": Q_WORK.tolist(),
        "I_work": I_full_a[:Q_WORK_N].tolist(),
        "cov_work": sim2["cov_work_obs"].tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF,
        "tau_near_deg": TAU_NEAR_DEG_SEP,
        "tau_chi2_gap": TAU_CHI2_GAP,
    })["deterministic_result"]
    g2_orig_res = o2a["deterministic_result"]
    g2_status_same = (g2_orig_res["status"] == g2_tr_res["status"])
    g2_chi2_diff = abs(float(g2_orig_res["chi2_per_dof"]) - float(g2_tr_res["chi2_per_dof"]))
    g2_pose_ok = True
    if g2_orig_res["status"] == "UNIQUE_POSE":
        Rg2b, tg2b = invert_common_rigid(Q, u, np.asarray(g2_tr_res["R"]), np.asarray(g2_tr_res["t"]))
        g2_pose_ok = (
            cls_relabel_map[g2_orig_res["selected_class"]] == g2_tr_res["selected_class"]
            and float(np.linalg.norm(tg2b - np.asarray(g2_orig_res["t"]))) <= 1e-3
            and rot_angle_deg(Rg2b, np.asarray(g2_orig_res["R"])) <= 0.05
        )
    checks["equivariance_0b2_hetero_and_fitter"] = {
        "hetero_subbead_curve_max_diff": het_max_diff,
        "coarse_worker_curve_max_diff": crs_max_diff,
        "status_match": g2_status_same,
        "chi2_per_dof_diff": g2_chi2_diff,
        "pose_and_class_equiv": g2_pose_ok,
        "pass": het_max_diff <= 1e-11 and crs_max_diff <= 1e-11 and g2_status_same and g2_chi2_diff <= 1e-8 and g2_pose_ok,
    }

    # 8. Gate 0B-3 Probe/Candidate/Class Relabeling Equivariance on Codex #1 §373.4 #3 Symmetric Tie Fixture!
    # 4 points at z=+/-4 and x=+/-4, 2 probes at z=7 and x=7 with b=0.8 (exact geometric tie!):
    # Swapping probe_00 <-> probe_01 AND swapping candidate/class labels MUST commit the EXACT SAME physical probe!
    sym_pts = {"p0": np.array([0., 0., 4.]), "p1": np.array([0., 0., -4.]), "p2": np.array([4., 0., 0.]), "p3": np.array([-4., 0., 0.])}
    probe_z7 = np.array([0., 0., 7.])
    probe_x7 = np.array([7., 0., 0.])

    def _mk_sym_ivs(anchor: np.ndarray, key_map: Dict[str, str]) -> Dict[str, List[str]]:
        out_iv = {}
        for k, pt in sym_pts.items():
            d = float_to_quantized_rat(float(np.linalg.norm(pt - anchor)))
            out_iv[key_map[k]] = [rat_to_str(max(Fraction(0), d - B_WORK_0B3_RAT)), rat_to_str(d + B_WORK_0B3_RAT)]
        return out_iv

    km_a = {"p0": "cand_00", "p1": "cand_01", "p2": "cand_02", "p3": "cand_03"}
    km_b = {"p0": "cand_03", "p1": "cand_02", "p2": "cand_01", "p3": "cand_00"}
    cm_a = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02", "cand_03": "EC_03"}
    cm_b = {"cand_03": "EC_09", "cand_02": "EC_08", "cand_01": "EC_07", "cand_00": "EC_06"}
    # Physical probe A (z=7) has priority_rank=0; physical probe B (x=7) has priority_rank=1.
    # Under relabeling, probe_00 <-> probe_01 swap labels while priority_rank stays bound to physical probe!
    pkt_tie_a = {
        "task": "gate0b3_commit",
        "compat_candidates": [{"cid": cid, "equiv_class": cls} for cid, cls in cm_a.items()],
        "catalog": [
            {"probe_id": "probe_00", "priority_rank": 0, "cand_intervals": _mk_sym_ivs(probe_z7, km_a)},
            {"probe_id": "probe_01", "priority_rank": 1, "cand_intervals": _mk_sym_ivs(probe_x7, km_a)},
        ],
    }
    pkt_tie_b = {
        "task": "gate0b3_commit",
        "compat_candidates": [{"cid": cid, "equiv_class": cls} for cid, cls in cm_b.items()],
        "catalog": [
            {"probe_id": "probe_00", "priority_rank": 1, "cand_intervals": _mk_sym_ivs(probe_x7, km_b)},
            {"probe_id": "probe_01", "priority_rank": 0, "cand_intervals": _mk_sym_ivs(probe_z7, km_b)},
        ],
    }
    res_tie_a = invoke_blind_worker(pkt_tie_a)["deterministic_result"]
    res_tie_b = invoke_blind_worker(pkt_tie_b)["deterministic_result"]
    phys_a = "Z7" if res_tie_a["committed_probe_id"] == "probe_00" else "X7"
    phys_b = "X7" if res_tie_b["committed_probe_id"] == "probe_00" else "Z7"
    checks["equivariance_0b3_relabeling_and_symmetric_tie"] = {
        "commit_id_a": res_tie_a["committed_probe_id"],
        "commit_id_b": res_tie_b["committed_probe_id"],
        "physical_probe_a": phys_a,
        "physical_probe_b": phys_b,
        "physical_probe_invariant": (phys_a == phys_b == "Z7"),
        "pass": (phys_a == phys_b == "Z7"),
    }

    # 9. Independent Zero-Intervention Continuation across all 5 worker tasks
    o1a_rep = invoke_blind_worker(p1a)
    o1l2a_rep = invoke_blind_worker(p1l2a)
    o2a_rep = invoke_blind_worker(p2a)
    c3a_rep = invoke_blind_worker(p3a)
    d3a_rep = invoke_blind_worker(p3d)
    checks["zero_intervention_continuation"] = {
        "l1_match": o1a["det_result_sha256"] == o1a_rep["det_result_sha256"],
        "l2_match": o1l2a["det_result_sha256"] == o1l2a_rep["det_result_sha256"],
        "g2_match": o2a["det_result_sha256"] == o2a_rep["det_result_sha256"],
        "g3_commit_match": c3a["det_result_sha256"] == c3a_rep["det_result_sha256"],
        "g3_decode_match": d3a["det_result_sha256"] == d3a_rep["det_result_sha256"],
    }
    checks["zero_intervention_continuation"]["pass"] = all(checks["zero_intervention_continuation"].values())

    # 10. Kernel Seccomp-BPF Network Deny & Worker Isolation Verification
    # (Cross-UID root-vault EACCES probe is enforced as a hard-stop when caller is uid=0 and recorded in operational metadata
    #  so deterministic_payload stays bit-identical across root_sealed_vault and unprivileged_nobody_replay!)
    harness_seccomp = verify_seccomp_network_blocked()
    vault_ok = True
    if sealed_vault_sentinel is not None and os.geteuid() == 0:
        def _drop_probe() -> None:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)

        p_chk = subprocess.run(
            [PROTENIX_PY, "-I", "-B", "-c", f"open({str(sealed_vault_sentinel)!r}, 'rb').read()"],
            preexec_fn=_drop_probe,
            close_fds=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        vault_ok = (p_chk.returncode != 0 and "PermissionError" in p_chk.stderr)
        if not vault_ok:
            raise HardStopError("ERR_SEALED_VAULT_READABLE_BY_NOBODY", {"rc": p_chk.returncode, "stderr": p_chk.stderr[-400:]})
    checks["seccomp_and_sealed_vault_isolation"] = {
        "harness_seccomp_all_blocked_eperm": harness_seccomp["all_blocked_eperm"],
        "workers_all_seccomp_eperm": _WORKER_AUDIT.all_seccomp_ok,
        "workers_all_nobody_no_groups": _WORKER_AUDIT.all_nobody_ok,
        "workers_all_flags_single_thread": _WORKER_AUDIT.all_flags_ok,
        "vault_isolation_enforced": vault_ok,
        "pass": harness_seccomp["all_blocked_eperm"] and _WORKER_AUDIT.all_seccomp_ok and _WORKER_AUDIT.all_nobody_ok and _WORKER_AUDIT.all_flags_ok and vault_ok,
    }

    overall = all(bool(v["pass"]) for v in checks.values())
    return {"checks": checks, "overall_pass": overall}


# ============================================================================
# Gate 0B-1: Sparse Interface Localization Alone (Layer 1 & Layer 2)
# ============================================================================

def _verify_and_score_pose_output(
    res: Dict[str, Any],
    R_true: np.ndarray,
    t_true: np.ndarray,
    *,
    P: Optional[np.ndarray] = None,
    R_local: Optional[np.ndarray] = None,
    restraints: Optional[List[Dict[str, Any]]] = None,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Independent verifier scoring:
      - Validates SO(3) strictly on every returned pose (hard stop on invalid SO(3));
      - Independently verifies `max_restraint_violation <= FEAS_EPS (1e-9)` whenever restraints are given!
      - Scores same-transform pose match (0.1 L, 15 deg).
    """
    if res["status"] != "UNIQUE_POSE" or res["R"] is None or res["t"] is None:
        return {"hit": 0, "so3_ok": True, "feas_ok": True, "max_viol": None, "t_err": None, "rot_err_deg": None}
    Rm = np.asarray(res["R"], dtype=np.float64)
    tm = np.asarray(res["t"], dtype=np.float64)
    v = validate_so3(Rm, EPS_ORTHO, EPS_DET)
    if not v["ok"]:
        raise HardStopError("ERR_OUTPUT_INVALID_SO3", {"validation": v})
    max_viol = None
    feas_ok = True
    if restraints is not None and P is not None and R_local is not None:
        max_viol = max((restraint_violation(r, P, R_local, Rm, tm) for r in restraints), default=0.0)
        feas_ok = (max_viol <= FEAS_EPS)
        if not feas_ok:
            raise HardStopError("ERR_WORKER_RETURNED_INFEASIBLE_POSE", {"max_viol": max_viol, "feas_eps": FEAS_EPS})
    m = same_transform_pose_match(Rm, tm, R_true, t_true, sym_ops=sym_ops, tol_t=POS_TOL_T, tol_deg=POS_TOL_DEG)
    return {
        "hit": 1 if m["matched"] else 0,
        "so3_ok": True,
        "feas_ok": feas_ok,
        "max_viol": max_viol,
        "t_err": round(float(m["t_err"]), 6),
        "rot_err_deg": round(float(m["rot_err_deg"]), 6),
    }


def run_gate0b1(ns: str) -> Dict[str, Any]:
    # ---------------- LAYER 1: FIXED CANDIDATE LIBRARY (LIBRARY-FIRST UNIFORM!) ----------------
    l1_tasks: Dict[str, Dict[str, Any]] = {}

    # 1a. Analytical zero-error software positive control (20/20)
    l1_ana_meta: List[Dict[str, Any]] = []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_ana", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        cands, t_idx, R_t, t_t, t_cls = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
        p_ids = rng.choice(P.shape[0], size=6, replace=False)
        r_ids = rng.choice(R_loc.shape[0], size=6, replace=False)
        rests = [
            {"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k]), "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k])}, P, R_loc, R_t, t_t), "tol": 1e-4 * SCALE_L}
            for k in range(6)
        ]
        order_r = rng.permutation(len(rests))
        rests = [rests[int(o)] for o in order_r]
        tk = f"L1_ana_{idx:02d}"
        l1_tasks[tk] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
        l1_ana_meta.append({"idx": idx, "tk": tk, "P": P, "R_loc": R_loc, "R_t": R_t, "t_t": t_t, "t_cls": t_cls, "t_idx": t_idx, "rests": rests})

    # 1b. Heterogeneous-forward verifier-certified identifiable positives (20 problems)
    l1_het_meta: List[Dict[str, Any]] = []
    l1_het_rej: Dict[str, int] = {}
    l1_het_attempts = 0
    l1_het_cap_exhausted = False
    l1_het_perm_unident = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_het", idx))
        built = False
        prob_attempts = 0
        while not built:
            if prob_attempts >= MAX_ATTEMPTS_PER_PROBLEM_L1:
                l1_het_cap_exhausted = True
                break
            prob_attempts += 1
            l1_het_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            cands, t_idx, R_t, t_t, t_cls = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
            P_true = P + rng.uniform(-0.015 * SCALE_L, 0.015 * SCALE_L, size=P.shape)
            R_true_loc = R_loc + rng.uniform(-0.015 * SCALE_L, 0.015 * SCALE_L, size=R_loc.shape)

            # Randomize marker roles (NO fixed indices!)
            p_perm = rng.permutation(P.shape[0])
            r_perm = rng.permutation(R_loc.shape[0])
            rests = []
            for k in range(4):
                pi, rj = int(p_perm[k]), int(r_perm[k])
                v_true = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_true, R_true_loc, R_t, t_t)
                eta = float(rng.uniform(-0.02 * SCALE_L, 0.02 * SCALE_L))
                rests.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": max(0.01, v_true + eta), "tol": 0.08 * SCALE_L})
            pi4, rj4 = int(p_perm[4]), int(r_perm[4])
            v_ub = evaluate_restraint_value({"kind": "dist_upper", "p_idx": pi4, "r_idx": rj4}, P_true, R_true_loc, R_t, t_t)
            rests.append({"kind": "dist_upper", "p_idx": pi4, "r_idx": rj4, "upper_bound": v_ub + 0.35 * SCALE_L, "tol": 0.0})
            p_air = sorted(int(p_perm[k]) for k in (5, 6, 7))
            r_air = sorted(int(r_perm[k]) for k in (5, 6, 7))
            v_air = evaluate_restraint_value({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air}, P_true, R_true_loc, R_t, t_t)
            rests.append({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air, "upper_bound": v_air + 0.30 * SCALE_L, "tol": 0.0})
            order_r = rng.permutation(len(rests))
            rests = [rests[int(o)] for o in order_r]

            compat_cls = {
                c["equiv_class"]
                for c in cands
                if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in rests) <= FEAS_EPS
            }
            if t_cls not in compat_cls:
                l1_het_rej["TRUE_NOT_FEASIBLE"] = l1_het_rej.get("TRUE_NOT_FEASIBLE", 0) + 1
                continue
            if compat_cls != {t_cls}:
                l1_het_rej["MULTI_COMPAT_CLASSES"] = l1_het_rej.get("MULTI_COMPAT_CLASSES", 0) + 1
                continue

            # Accepted! NOW build S_perm WITHOUT skipping or redrawing if legal set is empty!
            decoy_info = build_non_identity_decoy_restraints(rng, rests, P.shape[0], R_loc.shape[0])
            if not decoy_info["legal"]:
                l1_het_perm_unident += 1
            tk_s0, tk_loc, tk_perm = f"L1_het_{idx:02d}_S0", f"L1_het_{idx:02d}_LOC", f"L1_het_{idx:02d}_PERM"
            l1_tasks[tk_s0] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": None})
            l1_tasks[tk_loc] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
            if decoy_info["legal"]:
                l1_tasks[tk_perm] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": decoy_info["decoy"]})
            l1_het_meta.append({
                "idx": idx, "attempts": prob_attempts, "P": P, "R_loc": R_loc, "R_t": R_t, "t_t": t_t,
                "t_cls": t_cls, "t_idx": t_idx, "rests": rests, "decoy_info": decoy_info,
                "tk_s0": tk_s0, "tk_loc": tk_loc, "tk_perm": tk_perm if decoy_info["legal"] else None,
            })
            built = True

    # 1c. Sub-book 1b Weak/Contaminated (20 problems x 3 = 60 restraints; randomized pre-locked 12/60 slot mask!)
    rng_q1b = np.random.default_rng(derive_seed(ns, "0b1", "L1_1b_quota_mask"))
    contam_slots = set(int(x) for x in rng_q1b.choice(60, size=12, replace=False))
    l1_1b_meta: List[Dict[str, Any]] = []
    contam_attempts = 0
    realized_wrong = 0
    affected_problems = 0
    wrong_per_prob_hist: Dict[str, int] = {"0": 0, "1": 0, "2": 0, "3": 0}
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_1b", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        cands, t_idx, R_t, t_t, t_cls = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
        p_perm = rng.permutation(P.shape[0])
        r_perm = rng.permutation(R_loc.shape[0])
        rests = []
        prob_attempts_c = 0
        prob_wrong = 0
        for k in range(3):
            slot_id = 3 * idx + k
            pi, rj = int(p_perm[k]), int(r_perm[k])
            if slot_id in contam_slots:
                contam_attempts += 1
                prob_attempts_c += 1
                # Pick distinct random marker pair and draw contaminated short upper bound U[0.10L, 0.50L]
                # strictly WITHOUT checking truth (accidental-satisfied draws are RETAINED!)
                wp = int(p_perm[(k + 5) % P.shape[0]])
                wr = int(r_perm[(k + 4) % R_loc.shape[0]])
                false_ub = float(rng.uniform(0.10 * SCALE_L, 0.50 * SCALE_L))
                actual_d = evaluate_restraint_value({"kind": "dist_upper", "p_idx": wp, "r_idx": wr}, P, R_loc, R_t, t_t)
                if actual_d > false_ub + FEAS_EPS:
                    realized_wrong += 1
                    prob_wrong += 1
                rests.append({"kind": "dist_upper", "p_idx": wp, "r_idx": wr, "upper_bound": false_ub, "tol": 0.0})
            else:
                v_true = evaluate_restraint_value({"kind": "dist_upper", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t)
                rests.append({"kind": "dist_upper", "p_idx": pi, "r_idx": rj, "upper_bound": v_true + 0.30 * SCALE_L, "tol": 0.0})
        if prob_wrong > 0:
            affected_problems += 1
        wrong_per_prob_hist[str(prob_wrong)] = wrong_per_prob_hist.get(str(prob_wrong), 0) + 1
        order_r = rng.permutation(len(rests))
        rests = [rests[int(o)] for o in order_r]
        tk = f"L1_1b_{idx:02d}"
        l1_tasks[tk] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
        l1_1b_meta.append({"idx": idx, "tk": tk, "P": P, "R_loc": R_loc, "R_t": R_t, "t_t": t_t, "rests": rests, "contam_attempts": prob_attempts_c, "realized_wrong": prob_wrong})

    # 1d. Uncovered-library diagnostic book (10 problems: uniform library FIRST, independent uniform true pose omitted,
    # explicitly certifying ZERO compatible library classes before requiring 10/10 REFUSED_INFEASIBLE!)
    l1_unc_meta: List[Dict[str, Any]] = []
    l1_unc_rej: Dict[str, int] = {}
    l1_unc_attempts = 0
    l1_unc_cap_exhausted = False
    for idx in range(10):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_uncov", idx))
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_L1:
                l1_unc_cap_exhausted = True
                break
            pa += 1
            l1_unc_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            R_t = random_so3(rng)
            t_t = rng.uniform(-L1_DRAW_T_BOX, L1_DRAW_T_BOX, size=3)
            cands, _ = gen_disjoint_candidate_library_with_forced(rng, 64, [], t_box=L1_DRAW_T_BOX, avoid_pose=(R_t, t_t))
            p_ids = rng.choice(P.shape[0], size=6, replace=False)
            r_ids = rng.choice(R_loc.shape[0], size=6, replace=False)
            rests = [
                {"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k]), "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k])}, P, R_loc, R_t, t_t), "tol": 0.05 * SCALE_L}
                for k in range(6)
            ]
            n_compat = sum(
                1 for c in cands
                if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in rests) <= FEAS_EPS
            )
            if n_compat != 0:
                l1_unc_rej["ACCIDENTAL_LIBRARY_COMPAT"] = l1_unc_rej.get("ACCIDENTAL_LIBRARY_COMPAT", 0) + 1
                continue
            tk = f"L1_unc_{idx:02d}"
            l1_tasks[tk] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
            l1_unc_meta.append({"idx": idx, "tk": tk, "attempts": pa, "verified_zero_compat_library_classes": True})
            built = True

    # 1e. Layer 1 Counterexamples (7 explicit items: 1, 2, 3a physical C2, 3b disjoint 2-class, 4, 5, 6 OXY)
    rng_ce = np.random.default_rng(derive_seed(ns, "0b1", "L1_ce"))
    P_ce, R_ce = gen_nondegenerate_phantom(rng_ce)
    cands_ce, _, _, _, _ = gen_uniform_candidate_library_first(rng_ce, 64, t_box=L1_DRAW_T_BOX)
    l1_tasks["L1_ce1_slack"] = _serialize_0b1_l1_blind({"P": P_ce, "R_loc": R_ce, "candidates": cands_ce, "restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}]})

    P_ax = np.array([[0.0, 0.0, -0.5 * SCALE_L], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * SCALE_L]], dtype=np.float64)
    R_ax1 = np.eye(3, dtype=np.float64)
    R_ax2 = axis_angle_to_so3([0.0, 0.0, 1.0], math.pi / 2.0)
    t_ax = np.array([0.0, 0.0, 0.3 * SCALE_L], dtype=np.float64)
    cands_ax, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(R_ax1, t_ax, "ax1"), (R_ax2, t_ax, "ax2")], t_box=L1_DRAW_T_BOX)
    rests_ax = [{"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P_ax, R_ce, R_ax1, t_ax), "tol": 1e-4 * SCALE_L} for k in range(3)]
    l1_tasks["L1_ce2_axial"] = _serialize_0b1_l1_blind({"P": P_ax, "R_loc": R_ce, "candidates": cands_ax, "restraints": rests_ax})

    c2_fix = build_physical_c2_symmetry_fixture(L=SCALE_L)
    cands_3a, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(c2_fix["R_id"], c2_fix["t_dup"], "sym_same"), (c2_fix["R_c2"], c2_fix["t_dup"], "sym_same")], t_box=L1_DRAW_T_BOX, sym_ops=c2_fix["sym_ops_c2"])
    cands_3b, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(c2_fix["R_id"], c2_fix["t_dup"], "dup_A"), (c2_fix["R_c2"], c2_fix["t_dup"], "dup_B")], t_box=L1_DRAW_T_BOX)
    l1_tasks["L1_ce3a_sym_c2"] = _serialize_0b1_l1_blind({"P": c2_fix["P"], "R_loc": c2_fix["R_local"], "candidates": cands_3a, "restraints": c2_fix["restraints"]})
    l1_tasks["L1_ce3b_dup_2cls"] = _serialize_0b1_l1_blind({"P": c2_fix["P"], "R_loc": c2_fix["R_local"], "candidates": cands_3b, "restraints": c2_fix["restraints"]})
    l1_tasks["L1_ce4_empty"] = _serialize_0b1_l1_blind({"P": P_ce, "R_loc": R_ce, "candidates": cands_ce, "restraints": []})
    l1_tasks["L1_ce5_infeas"] = _serialize_0b1_l1_blind({"P": P_ce, "R_loc": R_ce, "candidates": cands_ce, "restraints": [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.05}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 9.0, "tol": 0.05}]})
    oxy = build_coplanar_oxy_counterexample(h=0.4 * SCALE_L, L=SCALE_L)
    cands_oxy, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(oxy["R_pos"], oxy["t_pos"], "oxy_pos"), (oxy["R_neg"], oxy["t_neg"], "oxy_neg")], t_box=L1_DRAW_T_BOX)
    l1_tasks["L1_ce6_oxy"] = _serialize_0b1_l1_blind({"P": oxy["P"], "R_loc": oxy["R_local"], "candidates": cands_oxy, "restraints": oxy["restraints"]})

    # Execute ALL Layer 1 tasks in shuffled isolated single-problem subprocesses!
    l1_res = _run_shuffled_isolated_tasks(np.random.default_rng(derive_seed(ns, "0b1", "L1_shuffle")), l1_tasks)

    # Adjudicate Layer 1
    l1_ana_records = []
    for m in l1_ana_meta:
        r_out = l1_res[m["tk"]]
        sc = _verify_and_score_pose_output(r_out["deterministic_result"], m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["rests"])
        l1_ana_records.append({"idx": m["idx"], "true_idx": m["t_idx"], "status": r_out["deterministic_result"]["status"], "hit": sc["hit"], "input_sha256": r_out["input_sha256"], "output_sha256": r_out["det_result_sha256"]})
    l1_ana_hits = sum(r["hit"] for r in l1_ana_records)

    l1_het_records = []
    l1_s0_hits_vec, l1_loc_hits_vec, l1_perm_hits_vec = [], [], []
    for m in l1_het_meta:
        rs0 = l1_res[m["tk_s0"]]
        rloc = l1_res[m["tk_loc"]]
        sc_s0 = _verify_and_score_pose_output(rs0["deterministic_result"], m["R_t"], m["t_t"])
        sc_loc = _verify_and_score_pose_output(rloc["deterministic_result"], m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["rests"])
        if m["tk_perm"] is not None:
            rperm = l1_res[m["tk_perm"]]
            sc_perm = _verify_and_score_pose_output(rperm["deterministic_result"], m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["decoy_info"]["decoy"])
            perm_hit: Optional[int] = sc_perm["hit"]
            perm_status = rperm["deterministic_result"]["status"]
            perm_budget = rperm["deterministic_result"]["budget"]
        else:
            perm_hit = None
            perm_status = "UNIDENTIFIED"
            perm_budget = None
        l1_s0_hits_vec.append(sc_s0["hit"])
        l1_loc_hits_vec.append(sc_loc["hit"])
        l1_perm_hits_vec.append(perm_hit)
        l1_het_records.append({
            "idx": m["idx"], "attempts": m["attempts"], "true_idx": m["t_idx"],
            "S0": {"status": rs0["deterministic_result"]["status"], "hit": sc_s0["hit"], "budget": rs0["deterministic_result"]["budget"]},
            "S_loc": {"status": rloc["deterministic_result"]["status"], "hit": sc_loc["hit"], "budget": rloc["deterministic_result"]["budget"], "t_err": sc_loc["t_err"], "rot_err_deg": sc_loc["rot_err_deg"], "traj_sha": rloc["deterministic_result"]["trajectory_digest"]},
            "S_perm": {"legal": m["decoy_info"]["legal"], "six_props_matched": m["decoy_info"]["six_props_matched"], "status": perm_status, "hit": perm_hit, "budget": perm_budget},
        })
    h_l1_s0 = sum(l1_s0_hits_vec)
    h_l1_loc = sum(l1_loc_hits_vec)
    h_l1_perm = sum(x for x in l1_perm_hits_vec if x is not None)
    l1_pair_s0 = _paired_comparison_stats(l1_loc_hits_vec, l1_s0_hits_vec)
    l1_pair_perm = _paired_comparison_stats(l1_loc_hits_vec, l1_perm_hits_vec)

    l1_1b_records = []
    for m in l1_1b_meta:
        ro = l1_res[m["tk"]]["deterministic_result"]
        sc = _verify_and_score_pose_output(ro, m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["rests"])
        l1_1b_records.append({"idx": m["idx"], "contam_attempts": m["contam_attempts"], "realized_wrong": m["realized_wrong"], "status": ro["status"], "hit": sc["hit"]})

    l1_unc_records = []
    for m in l1_unc_meta:
        ro = l1_res[m["tk"]]["deterministic_result"]
        l1_unc_records.append({"idx": m["idx"], "attempts": m["attempts"], "verified_zero_compat_library_classes": True, "status": ro["status"]})

    ce_l1 = {
        "slack": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l1_res["L1_ce1_slack"]["deterministic_result"]["status"]},
        "axial": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l1_res["L1_ce2_axial"]["deterministic_result"]["status"]},
        "sym_3a_physical_c2": {"n": 1, "expected": "UNIQUE_POSE", "status": l1_res["L1_ce3a_sym_c2"]["deterministic_result"]["status"], "physical_symmetry_verified": c2_fix["phys_3a_verif"]["is_physical_symmetry"]},
        "dup_3b_disjoint_2class": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l1_res["L1_ce3b_dup_2cls"]["deterministic_result"]["status"], "asymmetric_non_symmetry_verified": (not c2_fix["phys_3b_verif"]["is_physical_symmetry"])},
        "empty": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l1_res["L1_ce4_empty"]["deterministic_result"]["status"]},
        "infeasible": {"n": 1, "expected": "REFUSED_INFEASIBLE", "status": l1_res["L1_ce5_infeas"]["deterministic_result"]["status"]},
        "coplanar_oxy_6dist": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l1_res["L1_ce6_oxy"]["deterministic_result"]["status"], "n_compat_classes": len(l1_res["L1_ce6_oxy"]["deterministic_result"]["compatible_classes"]), "det_pos": oxy["det_pos"], "det_neg": oxy["det_neg"]},
    }
    l1_ce_pass = all(v["status"] == v["expected"] for v in ce_l1.values()) and ce_l1["coplanar_oxy_6dist"]["n_compat_classes"] == 2
    l1_unc_refused = sum(1 for r in l1_unc_records if r["status"] == "REFUSED_INFEASIBLE")
    l1_unc_pass = (not l1_unc_cap_exhausted) and (len(l1_unc_records) == 10) and (l1_unc_refused == 10)
    l1_pass = (
        (not l1_het_cap_exhausted)
        and (len(l1_het_records) == 20)
        and (l1_ana_hits == 20)
        and (h_l1_loc >= 16)
        and (l1_pair_s0["net"] is not None and l1_pair_s0["net"] >= 4)
        and (l1_pair_perm["net"] is not None and l1_pair_perm["net"] >= 4)
        and (l1_het_perm_unident == 0)
        and l1_unc_pass
        and l1_ce_pass
    )

    # ---------------- LAYER 2: CONTINUOUS SE(3) PROPOSAL ----------------
    l2_tasks: Dict[str, Dict[str, Any]] = {}

    # 2a. Analytical 4-anchor x 3-mobile software positive control (20/20)
    l2_2a_meta: List[Dict[str, Any]] = []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_2a", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-L2_2A_DRAW_T_BOX, L2_2A_DRAW_T_BOX, size=3)
        # Pick 4 well-conditioned fixed & 3 non-collinear mobile markers randomly ordered
        p_ids = list(rng.choice(P.shape[0], size=4, replace=False))
        r_ids = list(rng.choice(R_loc.shape[0], size=3, replace=False))
        # Ensure non-degenerate simplex/triangle for analytical exactness
        for _ in range(50):
            s_m = np.linalg.svd(2.0 * (P[p_ids[1:]] - P[p_ids[0:1]]), compute_uv=False)
            R3 = R_loc[r_ids]
            s_u = np.linalg.svd((R3 - np.mean(R3, axis=0)[None, :]).T, compute_uv=False)
            if len(s_m) == 3 and float(s_m[2]) > 0.3 * SCALE_L and len(s_u) >= 2 and float(s_u[1]) > 0.2 * SCALE_L:
                break
            p_ids = list(rng.choice(P.shape[0], size=4, replace=False))
            r_ids = list(rng.choice(R_loc.shape[0], size=3, replace=False))
        rests = [
            {"kind": "dist_exact", "p_idx": int(pi), "r_idx": int(rj), "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": int(pi), "r_idx": int(rj)}, P, R_loc, R_t, t_t), "tol": 1e-4 * SCALE_L}
            for pi in p_ids for rj in r_ids
        ]
        order_r = rng.permutation(len(rests))
        rests = [rests[int(o)] for o in order_r]
        tk = f"L2_2a_{idx:02d}"
        l2_tasks[tk] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests, "domain_t_bound": OMEGA_L2_T_BOUND})
        l2_2a_meta.append({"idx": idx, "tk": tk, "P": P, "R_loc": R_loc, "R_t": R_t, "t_t": t_t, "rests": rests})

    # 2-main. Heterogeneous continuous identifiable positives (20 problems, strict FEAS_EPS = 1e-9 certificate!)
    delta_m_l2 = 0.0012 * SCALE_L
    eta_m_l2 = 0.0012 * SCALE_L
    delta_max_l2 = 2.0 * math.sqrt(3.0) * delta_m_l2 + eta_m_l2
    tol_l2 = 0.008 * SCALE_L
    eps_tot_l2 = tol_l2 + FEAS_EPS + delta_max_l2

    l2_m_meta: List[Dict[str, Any]] = []
    l2_m_rej: Dict[str, int] = {}
    l2_m_attempts = 0
    l2_m_cap_exhausted = False
    l2_m_perm_unident = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_main", idx))
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_L2:
                l2_m_cap_exhausted = True
                break
            pa += 1
            l2_m_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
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
                l2_m_rej["LOW_SIMPLEX_CONDITIONING"] = l2_m_rej.get("LOW_SIMPLEX_CONDITIONING", 0) + 1
                continue

            R_t = random_so3(rng)
            t_t = rng.uniform(-L2_MAIN_DRAW_T_BOX, L2_MAIN_DRAW_T_BOX, size=3)
            R3 = R_loc[best_r]
            cr = np.mean(R3, axis=0)

            rho_max = 0.0
            for rj in best_r:
                # d* strictly on unperturbed nominal geometry (P, R_loc)!
                ds = [evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t) for pi in best_p]
                betas = [eps_tot_l2 * (2.0 * d + eps_tot_l2) for d in ds]
                rhs_norm = float(np.linalg.norm([betas[i] + betas[0] for i in range(1, 4)]))
                rho_max = max(rho_max, rhs_norm / best_sm)
            sin_half = min(1.0, math.sqrt(3.0) * rho_max / (2.0 * best_s2))
            theta_bound_deg = 2.0 * math.degrees(math.asin(sin_half))
            t_bound_err = rho_max + 2.0 * sin_half * float(np.linalg.norm(cr))
            if not (theta_bound_deg < 14.5 and t_bound_err < 0.95):
                l2_m_rej["CERT_BOUND_EXCEEDED"] = l2_m_rej.get("CERT_BOUND_EXCEEDED", 0) + 1
                continue

            P_true = P + rng.uniform(-delta_m_l2, delta_m_l2, size=P.shape)
            R_true_loc = R_loc + rng.uniform(-delta_m_l2, delta_m_l2, size=R_loc.shape)
            rests = []
            for pi in best_p:
                for rj in best_r:
                    vt = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_true, R_true_loc, R_t, t_t)
                    eta = float(rng.uniform(-eta_m_l2, eta_m_l2))
                    rests.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": max(0.01, vt + eta), "tol": tol_l2})
            order_r = rng.permutation(len(rests))
            rests = [rests[int(o)] for o in order_r]
            if max(restraint_violation(r, P, R_loc, R_t, t_t) for r in rests) > FEAS_EPS:
                l2_m_rej["TRUE_NOT_FEASIBLE"] = l2_m_rej.get("TRUE_NOT_FEASIBLE", 0) + 1
                continue

            # Accepted! Build S_perm WITHOUT skipping or redrawing!
            decoy_info = build_non_identity_decoy_restraints(rng, rests, P.shape[0], R_loc.shape[0])
            if not decoy_info["legal"]:
                l2_m_perm_unident += 1
            tk_s0, tk_loc, tk_perm = f"L2_main_{idx:02d}_S0", f"L2_main_{idx:02d}_LOC", f"L2_main_{idx:02d}_PERM"
            l2_tasks[tk_s0] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": None, "domain_t_bound": OMEGA_L2_T_BOUND})
            l2_tasks[tk_loc] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests, "domain_t_bound": OMEGA_L2_T_BOUND})
            if decoy_info["legal"]:
                l2_tasks[tk_perm] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": decoy_info["decoy"], "domain_t_bound": OMEGA_L2_T_BOUND})
            l2_m_meta.append({
                "idx": idx, "attempts": pa, "P": P, "R_loc": R_loc, "R_t": R_t, "t_t": t_t, "rests": rests,
                "theta_bound_deg": round(theta_bound_deg, 6), "t_bound_err": round(t_bound_err, 6),
                "decoy_info": decoy_info, "tk_s0": tk_s0, "tk_loc": tk_loc, "tk_perm": tk_perm if decoy_info["legal"] else None,
            })
            built = True

    # 2b. Exploratory realistic weak-cue continuous book (20 problems: 2 dist_upper + 1 3x3 AIR patch, 0 contamination, 0 noise)
    l2_2b_meta: List[Dict[str, Any]] = []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_2b", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-L2_MAIN_DRAW_T_BOX, L2_MAIN_DRAW_T_BOX, size=3)
        p_perm = rng.permutation(P.shape[0])
        r_perm = rng.permutation(R_loc.shape[0])
        rests = [
            {"kind": "dist_upper", "p_idx": int(p_perm[0]), "r_idx": int(r_perm[0]), "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": int(p_perm[0]), "r_idx": int(r_perm[0])}, P, R_loc, R_t, t_t) + 0.35 * SCALE_L, "tol": 0.0},
            {"kind": "dist_upper", "p_idx": int(p_perm[1]), "r_idx": int(r_perm[1]), "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": int(p_perm[1]), "r_idx": int(r_perm[1])}, P, R_loc, R_t, t_t) + 0.35 * SCALE_L, "tol": 0.0},
            {"kind": "air_patch", "p_indices": sorted(int(p_perm[k]) for k in (2, 3, 4)), "r_indices": sorted(int(r_perm[k]) for k in (2, 3, 4)), "upper_bound": evaluate_restraint_value({"kind": "air_patch", "p_indices": sorted(int(p_perm[k]) for k in (2, 3, 4)), "r_indices": sorted(int(r_perm[k]) for k in (2, 3, 4))}, P, R_loc, R_t, t_t) + 0.30 * SCALE_L, "tol": 0.0},
        ]
        order_r = rng.permutation(len(rests))
        rests = [rests[int(o)] for o in order_r]
        tk = f"L2_2b_{idx:02d}"
        l2_tasks[tk] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests, "domain_t_bound": OMEGA_L2_T_BOUND})
        l2_2b_meta.append({"idx": idx, "tk": tk})

    # 2e. Layer 2 Counterexamples (8 explicit items including dedicated 3-point coplanar mirror trilateration trigger!)
    l2_tasks["L2_ce1_slack"] = _serialize_0b1_l2_blind({"P": P_ce, "R_loc": R_ce, "restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}]})
    l2_tasks["L2_ce2_axial"] = _serialize_0b1_l2_blind({"P": P_ax, "R_loc": R_ce, "restraints": rests_ax})
    l2_tasks["L2_ce3a_sym_c2"] = _serialize_0b1_l2_blind({"P": c2_fix["P"], "R_loc": c2_fix["R_local"], "sym_ops": c2_fix["sym_ops_c2"], "restraints": c2_fix["restraints"]})
    l2_tasks["L2_ce3b_dup_2cls"] = _serialize_0b1_l2_blind({"P": c2_fix["P"], "R_loc": c2_fix["R_local"], "sym_ops": [{"name": "identity"}], "restraints": c2_fix["restraints"]})
    l2_tasks["L2_ce4_empty"] = _serialize_0b1_l2_blind({"P": P_ce, "R_loc": R_ce, "restraints": []})
    l2_tasks["L2_ce5_infeas_contradict"] = _serialize_0b1_l2_blind({"P": P_ce, "R_loc": R_ce, "restraints": [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.000, "tol": 0.001}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.003, "tol": 0.001}]})
    l2_tasks["L2_ce6a_oxy_6dist"] = _serialize_0b1_l2_blind({"P": oxy["P"], "R_loc": oxy["R_local"], "restraints": oxy["restraints"]})

    # Dedicated 3-point coplanar-mirror trilateration fixture (actually exercises _trilateration_proposals 2D +/- normal branch!)
    P_mir = np.array([[0.0, 0.0, 0.0], [SCALE_L, 0.0, 0.0], [0.0, SCALE_L, 0.0]], dtype=np.float64)
    R_mir = np.array([[0.0, 0.0, 0.0], [0.4 * SCALE_L, 0.0, 0.0], [0.0, 0.4 * SCALE_L, 0.0]], dtype=np.float64)
    t_mir_pos = np.array([0.2 * SCALE_L, 0.2 * SCALE_L, 0.4 * SCALE_L], dtype=np.float64)
    t_mir_neg = np.array([0.2 * SCALE_L, 0.2 * SCALE_L, -0.4 * SCALE_L], dtype=np.float64)
    rests_mir = [
        {"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_mir, R_mir, np.eye(3), t_mir_pos), "tol": 1e-4 * SCALE_L}
        for pi in range(3) for rj in range(3)
    ]
    l2_tasks["L2_ce6b_coplanar_3pt_mirror"] = _serialize_0b1_l2_blind({"P": P_mir, "R_loc": R_mir, "restraints": rests_mir})

    # Execute ALL Layer 2 tasks in shuffled isolated single-problem subprocesses!
    l2_res = _run_shuffled_isolated_tasks(np.random.default_rng(derive_seed(ns, "0b1", "L2_shuffle")), l2_tasks)

    # Adjudicate Layer 2
    l2_2a_records = []
    for m in l2_2a_meta:
        ro = l2_res[m["tk"]]
        sc = _verify_and_score_pose_output(ro["deterministic_result"], m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["rests"])
        l2_2a_records.append({"idx": m["idx"], "status": ro["deterministic_result"]["status"], "hit": sc["hit"], "max_viol": sc["max_viol"], "budget": ro["deterministic_result"]["budget"]})
    h_l2_2a = sum(r["hit"] for r in l2_2a_records)

    l2_m_records = []
    l2_s0_vec, l2_loc_vec, l2_perm_vec = [], [], []
    l2_cov = 0
    for m in l2_m_meta:
        rs0 = l2_res[m["tk_s0"]]
        rloc = l2_res[m["tk_loc"]]
        sc_s0 = _verify_and_score_pose_output(rs0["deterministic_result"], m["R_t"], m["t_t"])
        sc_loc = _verify_and_score_pose_output(rloc["deterministic_result"], m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["rests"])
        # Untruncated proposal coverage check across ALL returned proposed_modes!
        modes_all = rloc["deterministic_result"].get("proposed_modes") or []
        if len(modes_all) != int(rloc["deterministic_result"].get("n_clusters", len(modes_all))):
            raise HardStopError("ERR_L2_TRUNCATED_MODES", {"len_modes": len(modes_all), "n_clusters": rloc["deterministic_result"].get("n_clusters")})
        covered = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), m["R_t"], m["t_t"])["matched"] for md in modes_all)
        if covered:
            l2_cov += 1
        if m["tk_perm"] is not None:
            rperm = l2_res[m["tk_perm"]]
            sc_perm = _verify_and_score_pose_output(rperm["deterministic_result"], m["R_t"], m["t_t"], P=m["P"], R_local=m["R_loc"], restraints=m["decoy_info"]["decoy"])
            perm_hit: Optional[int] = sc_perm["hit"]
            perm_status = rperm["deterministic_result"]["status"]
            perm_budget = rperm["deterministic_result"]["budget"]
        else:
            perm_hit = None
            perm_status = "UNIDENTIFIED"
            perm_budget = None
        l2_s0_vec.append(sc_s0["hit"])
        l2_loc_vec.append(sc_loc["hit"])
        l2_perm_vec.append(perm_hit)
        l2_m_records.append({
            "idx": m["idx"], "attempts": m["attempts"],
            "cert_theta_deg": m["theta_bound_deg"], "cert_t_err": m["t_bound_err"],
            "proposal_covered": covered, "n_clusters_untruncated": len(modes_all),
            "S0": {"status": rs0["deterministic_result"]["status"], "hit": sc_s0["hit"], "budget": rs0["deterministic_result"]["budget"]},
            "S_loc": {"status": rloc["deterministic_result"]["status"], "hit": sc_loc["hit"], "max_viol": sc_loc["max_viol"], "t_err": sc_loc["t_err"], "rot_err_deg": sc_loc["rot_err_deg"], "budget": rloc["deterministic_result"]["budget"], "traj_sha": rloc["deterministic_result"]["trajectory_digest"]},
            "S_perm": {"legal": m["decoy_info"]["legal"], "six_props_matched": m["decoy_info"]["six_props_matched"], "status": perm_status, "hit": perm_hit, "budget": perm_budget},
        })
    h_l2_s0 = sum(l2_s0_vec)
    h_l2_loc = sum(l2_loc_vec)
    h_l2_perm = sum(x for x in l2_perm_vec if x is not None)
    l2_pair_s0 = _paired_comparison_stats(l2_loc_vec, l2_s0_vec)
    l2_pair_perm = _paired_comparison_stats(l2_loc_vec, l2_perm_vec)

    l2_2b_records = [{"idx": m["idx"], "status": l2_res[m["tk"]]["deterministic_result"]["status"], "n_clusters": l2_res[m["tk"]]["deterministic_result"]["n_clusters"]} for m in l2_2b_meta]

    ce_oxy = l2_res["L2_ce6a_oxy_6dist"]["deterministic_result"]
    oxy_pos_found = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), oxy["R_pos"], oxy["t_pos"])["matched"] for md in (ce_oxy.get("proposed_modes") or []))
    oxy_neg_found = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), oxy["R_neg"], oxy["t_neg"])["matched"] for md in (ce_oxy.get("proposed_modes") or []))

    ce_mir = l2_res["L2_ce6b_coplanar_3pt_mirror"]["deterministic_result"]
    mir_pos_found = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), np.eye(3), t_mir_pos)["matched"] for md in (ce_mir.get("proposed_modes") or []))
    mir_neg_found = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), np.eye(3), t_mir_neg)["matched"] for md in (ce_mir.get("proposed_modes") or []))
    mir_tril_count = int(ce_mir["budget"]["n_trilateration_proposals"])

    ce_infeas_l2 = l2_res["L2_ce5_infeas_contradict"]["deterministic_result"]
    ce_l2 = {
        "slack": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce1_slack"]["deterministic_result"]["status"]},
        "axial": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce2_axial"]["deterministic_result"]["status"]},
        "sym_3a_physical_c2": {"n": 1, "expected": "UNIQUE_POSE", "status": l2_res["L2_ce3a_sym_c2"]["deterministic_result"]["status"], "physical_symmetry_verified": c2_fix["phys_3a_verif"]["is_physical_symmetry"]},
        "dup_3b_disjoint_2class": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce3b_dup_2cls"]["deterministic_result"]["status"], "asymmetric_non_symmetry_verified": (not c2_fix["phys_3b_verif"]["is_physical_symmetry"])},
        "empty": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce4_empty"]["deterministic_result"]["status"]},
        "infeasible_contradict_0p003_tol_0p001": {"n": 1, "expected": "REFUSED_INFEASIBLE", "status": ce_infeas_l2["status"], "infeasibility_kind": ce_infeas_l2.get("infeasibility_kind")},
        "coplanar_oxy_6dist": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce_oxy["status"], "found_both_plus_minus_h": oxy_pos_found and oxy_neg_found, "n_trilateration_proposals": int(ce_oxy["budget"]["n_trilateration_proposals"]), "solved_via": "multistart_LM_not_3pt_trilateration"},
        "coplanar_3pt_mirror_trilateration": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce_mir["status"], "found_both_plus_minus_h": mir_pos_found and mir_neg_found, "n_trilateration_proposals": mir_tril_count},
    }
    l2_ce_pass = (
        all(v["status"] == v["expected"] for v in ce_l2.values())
        and ce_l2["infeasible_contradict_0p003_tol_0p001"]["infeasibility_kind"] == "PROVEN_PAIRWISE_CONTRADICTION"
        and ce_l2["coplanar_oxy_6dist"]["found_both_plus_minus_h"]
        and ce_l2["coplanar_3pt_mirror_trilateration"]["found_both_plus_minus_h"]
        and mir_tril_count >= 2
    )
    l2_pass = (
        (not l2_m_cap_exhausted)
        and (len(l2_m_records) == 20)
        and (h_l2_2a == 20)
        and (h_l2_loc >= 16)
        and (l2_pair_s0["net"] is not None and l2_pair_s0["net"] >= 4)
        and (l2_pair_perm["net"] is not None and l2_pair_perm["net"] >= 4)
        and (l2_m_perm_unident == 0)
        and l2_ce_pass
    )

    return {
        "layer1": {
            "analytical_pos_ctrl": {"n_problems": 20, "hits": l1_ana_hits, "pass": l1_ana_hits == 20, "problems": l1_ana_records},
            "hetero_identifiable": {
                "n_planned": 20, "n_accepted": len(l1_het_records), "effective_denominator": 20,
                "generation_log": {"attempted": l1_het_attempts, "accepted": len(l1_het_records), "rejected_total": l1_het_attempts - len(l1_het_records), "rejection_reasons": l1_het_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_L1, "cap_exhausted": l1_het_cap_exhausted},
                "any_in_pool_coverage_by_construction": 20,
                "S0_hits": h_l1_s0, "S_loc_hits": h_l1_loc, "S_perm_hits": h_l1_perm,
                "paired_S_loc_vs_S0": l1_pair_s0,
                "paired_S_loc_vs_S_perm": l1_pair_perm,
                "perm_unidentified_count": l1_het_perm_unident,
                "problems": l1_het_records,
            },
            "subbook_1b_weak_noisy": {
                "n_problems": 20, "total_restraints": 60, "contamination_quota": 12,
                "contamination_attempts": contam_attempts, "realized_wrong_restraints": realized_wrong,
                "affected_problems": affected_problems, "wrong_per_problem_hist": wrong_per_prob_hist,
                "n_unique_correct": sum(r["hit"] for r in l1_1b_records),
                "n_refused_infeasible": sum(1 for r in l1_1b_records if r["status"] == "REFUSED_INFEASIBLE"),
                "n_ambiguous": sum(1 for r in l1_1b_records if r["status"] == "AMBIGUOUS_MULTI_CLASS"),
                "problems": l1_1b_records,
            },
            "uncovered_library_diag": {
                "n_planned": 10, "n_accepted": len(l1_unc_records),
                "generation_log": {"attempted": l1_unc_attempts, "accepted": len(l1_unc_records), "rejected_total": l1_unc_attempts - len(l1_unc_records), "rejection_reasons": l1_unc_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_L1, "cap_exhausted": l1_unc_cap_exhausted},
                "any_in_pool_coverage": 0, "n_refused_infeasible": l1_unc_refused,
                "n_false_unique": sum(1 for r in l1_unc_records if r["status"] == "UNIQUE_POSE"),
                "pass": l1_unc_pass, "problems": l1_unc_records,
            },
            "counterexamples": {"cases": ce_l1, "pass": l1_ce_pass},
            "layer1_pass": l1_pass,
        },
        "layer2": {
            "subbook_2a_analytical": {"n_problems": 20, "hits": h_l2_2a, "pass": h_l2_2a == 20, "problems": l2_2a_records},
            "subbook_2main_hetero": {
                "n_planned": 20, "n_accepted": len(l2_m_records), "effective_denominator": 20,
                "generation_log": {"attempted": l2_m_attempts, "accepted": len(l2_m_records), "rejected_total": l2_m_attempts - len(l2_m_records), "rejection_reasons": l2_m_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_L2, "cap_exhausted": l2_m_cap_exhausted},
                "proposal_coverage": l2_cov,
                "conditional_selection_given_covered": (h_l2_loc / float(l2_cov)) if l2_cov > 0 else None,
                "conditional_selection_undefined_reason": ("ZERO_COVERED" if l2_cov == 0 else None),
                "S0_hits": h_l2_s0, "S_loc_hits": h_l2_loc, "S_perm_hits": h_l2_perm,
                "paired_S_loc_vs_S0": l2_pair_s0,
                "paired_S_loc_vs_S_perm": l2_pair_perm,
                "perm_unidentified_count": l2_m_perm_unident,
                "max_certified_global_theta_deg": max((r["cert_theta_deg"] for r in l2_m_records), default=None),
                "max_certified_global_t_err": max((r["cert_t_err"] for r in l2_m_records), default=None),
                "problems": l2_m_records,
            },
            "subbook_2b_weak_exploratory": {
                "n_problems": 20, "exploratory_only": True,
                "composition": "2 dist_upper (+0.35L) + 1 3x3 air_patch (+0.30L); 0 contamination; 0 hetero perturbation",
                "n_ambiguous": sum(1 for r in l2_2b_records if r["status"] == "AMBIGUOUS_MULTI_CLASS"),
                "n_unique": sum(1 for r in l2_2b_records if r["status"] == "UNIQUE_POSE"),
                "n_refused": sum(1 for r in l2_2b_records if r["status"] == "REFUSED_INFEASIBLE"),
                "problems": l2_2b_records,
            },
            "counterexamples": {"cases": ce_l2, "pass": l2_ce_pass},
            "layer2_pass": l2_pass,
        },
        "overall_pass": l1_pass and l2_pass,
    }


# ============================================================================
# Gate 0B-2: Conditional Scattering (SAXS/SANS) on Weak Localization Directions
# ============================================================================

def _curve_smoothness_norm(I_vec: np.ndarray) -> float:
    d2 = np.diff(I_vec, n=2)
    return float(np.linalg.norm(d2))


def run_gate0b2(ns: str) -> Dict[str, Any]:
    g2_tasks: Dict[str, Dict[str, Any]] = {}
    g2_meta: List[Dict[str, Any]] = []
    g2_rej: Dict[str, int] = {}
    gen_attempts = 0
    cap_exhausted = False
    scram_unident = 0

    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b2", "main_v2", idx))
        want_equal_rg = (idx < 6)
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_G2:
                cap_exhausted = True
                break
            pa += 1
            gen_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            if want_equal_rg:
                P = P * np.array([1.8, 0.7, 0.5], dtype=np.float64)
                R_loc = R_loc * np.array([1.8, 0.6, 0.45], dtype=np.float64)
                R_loc = R_loc - np.mean(R_loc, axis=0, keepdims=True)
                # Randomly pick which mobile marker sits at COM (no fixed marker index 0!)
                com_r = int(rng.integers(0, R_loc.shape[0]))
                R_loc[com_r] = np.zeros(3, dtype=np.float64)
                other_r = [j for j in range(R_loc.shape[0]) if j != com_r]
                R_loc[other_r] -= np.mean(R_loc[other_r], axis=0)[None, :]
            else:
                R_loc = R_loc - np.mean(R_loc, axis=0, keepdims=True)
                com_r = -1

            P_w = np.ones(P.shape[0], dtype=np.float64)
            R_w = np.ones(R_loc.shape[0], dtype=np.float64)
            R_t = random_so3(rng)
            t_t = rng.uniform(-G2_DRAW_T_BOX, G2_DRAW_T_BOX, size=3)
            p_perm = rng.permutation(P.shape[0])
            r_perm = rng.permutation(R_loc.shape[0])

            if want_equal_rg:
                p0, p1 = int(p_perm[0]), int(p_perm[1])
                loc_rests = [
                    {"kind": "dist_exact", "p_idx": p0, "r_idx": com_r, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": p0, "r_idx": com_r}, P, R_loc, R_t, t_t), "tol": 0.06 * SCALE_L},
                    {"kind": "dist_exact", "p_idx": p1, "r_idx": com_r, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": p1, "r_idx": com_r}, P, R_loc, R_t, t_t), "tol": 0.06 * SCALE_L},
                ]
                comp_poses = []
                for k_c in range(3):
                    Ra = axis_angle_to_so3(rng.normal(size=3), float(rng.uniform(0.9, 2.3))) @ R_t
                    if poses_disjoint_under_symmetry(Ra, t_t, R_t, t_t, sep_t=0.25 * SCALE_L, sep_deg=35.0):
                        comp_poses.append((project_so3(Ra), t_t.copy(), f"cls_alt_{k_c}"))
                if len(comp_poses) < 2:
                    g2_rej["INSUFFICIENT_ALT_POSES"] = g2_rej.get("INSUFFICIENT_ALT_POSES", 0) + 1
                    continue
                rg_true = compute_rg_from_coords(np.vstack([P, apply_pose(R_loc, R_t, t_t)]), np.concatenate([P_w, R_w]))
                if any(abs(compute_rg_from_coords(np.vstack([P, apply_pose(R_loc, Rc, tc)]), np.concatenate([P_w, R_w])) - rg_true) > 1e-6 for Rc, tc, _ in comp_poses):
                    g2_rej["RG_NOT_EQUAL"] = g2_rej.get("RG_NOT_EQUAL", 0) + 1
                    continue
            else:
                p0, p1 = int(p_perm[0]), int(p_perm[1])
                r0, r1 = int(r_perm[0]), int(r_perm[1])
                b0_w = t_t + R_t @ R_loc[r0]
                b1_w = t_t + R_t @ R_loc[r1]
                hinge_axis = b1_w - b0_w
                if float(np.linalg.norm(hinge_axis)) < 0.2 * SCALE_L:
                    g2_rej["SHORT_HINGE_AXIS"] = g2_rej.get("SHORT_HINGE_AXIS", 0) + 1
                    continue
                loc_rests = [
                    {"kind": "dist_exact", "p_idx": p0, "r_idx": r0, "value": float(np.linalg.norm(b0_w - P[p0])), "tol": 0.06 * SCALE_L},
                    {"kind": "dist_exact", "p_idx": p1, "r_idx": r1, "value": float(np.linalg.norm(b1_w - P[p1])), "tol": 0.06 * SCALE_L},
                ]
                comp_poses = []
                for ang in (math.pi * 0.45, math.pi * 0.95, math.pi * 1.45):
                    Q_h = axis_angle_to_so3(hinge_axis, ang)
                    R_alt = project_so3(Q_h @ R_t)
                    t_alt = b0_w - R_alt @ R_loc[r0]
                    if np.all(np.abs(t_alt) <= G2_DRAW_T_BOX) and poses_disjoint_under_symmetry(R_alt, t_alt, R_t, t_t, sep_t=0.25 * SCALE_L, sep_deg=35.0):
                        comp_poses.append((R_alt, t_alt, f"cls_hinge_{len(comp_poses)}"))
                if len(comp_poses) < 2:
                    g2_rej["INSUFFICIENT_HINGE_POSES"] = g2_rej.get("INSUFFICIENT_HINGE_POSES", 0) + 1
                    continue

            cands, cls_map = gen_disjoint_candidate_library_with_forced(
                rng, 64, [(R_t, t_t, "cls_true")] + comp_poses, t_box=G2_DRAW_T_BOX
            )
            t_cls = cls_map["cls_true"]
            loc_compat = [c for c in cands if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in loc_rests) <= FEAS_EPS]
            if len({c["equiv_class"] for c in loc_compat}) < 2:
                g2_rej["LOC_NOT_WEAK"] = g2_rej.get("LOC_NOT_WEAK", 0) + 1
                continue

            # INDEPENDENT NOISE-FREE RELATIVE SEPARATION CERTIFICATE (under pre-locked Gaussian AR(1) model):
            # Computed strictly on NOISE-FREE heterogeneous signal `I_sig_true` BEFORE drawing realized noise!
            sim_true = _simulate_hetero_scattering_signal_and_obs(rng, P, P_w, R_loc, R_w, R_t, t_t)
            I_sig_work = sim_true["I_sig"][:Q_WORK_N]
            cov_true_work = sim_true["cov_true_work"]
            weights_all = np.concatenate([P_w, R_w])
            I_w_true = debye_scattering(np.vstack([P, apply_pose(R_loc, R_t, t_t)]), weights_all, Q_WORK, SIGMA_WORK_FF)
            fit_t_nf = whitened_nuisance_fit(I_sig_work, I_w_true, Q_WORK, cov_true_work)
            dof_nf = max(1, Q_WORK_N - fit_t_nf["nuisance_dim"])
            if fit_t_nf["chi2"] / float(dof_nf) > 2.0:
                g2_rej["NOISEFREE_MODEL_MISMATCH"] = g2_rej.get("NOISEFREE_MODEL_MISMATCH", 0) + 1
                continue
            min_sep_nf = float("inf")
            min_chi2_gap_nf = float("inf")
            for c in loc_compat:
                if c["equiv_class"] == t_cls:
                    continue
                I_w_c = debye_scattering(np.vstack([P, apply_pose(R_loc, np.asarray(c["R"]), np.asarray(c["t"]))]), weights_all, Q_WORK, SIGMA_WORK_FF)
                fit_c_nf = whitened_nuisance_fit(I_sig_work, I_w_c, Q_WORK, cov_true_work)
                min_sep_nf = min(min_sep_nf, float(np.linalg.norm(fit_t_nf["m_perp_bg"] - fit_c_nf["m_perp_bg"])))
                min_chi2_gap_nf = min(min_chi2_gap_nf, float(fit_c_nf["chi2"] - fit_t_nf["chi2"]))
            if min_sep_nf < 10.0 or min_chi2_gap_nf < 25.0:
                g2_rej["NOISEFREE_SEP_TOO_SMALL"] = g2_rej.get("NOISEFREE_SEP_TOO_SMALL", 0) + 1
                continue

            # Accepted! Now construct 100% BLIND working-side S_loc + S_scram control WITHOUT inspecting t_cls!
            # Legal pool: all localization-compatible classes EXCEPT the working-observed minimum-chi2 class
            # (guarantees canonical non-identity in curve space while remaining 100% blind to hidden t_cls
            #  AND 100% localization-consistent; accidental true hits are RETAINED!).
            I_obs = sim_true["I_obs"]
            cov_work_obs = sim_true["cov_work_obs"]
            best_work_cls = None
            best_work_chi2 = float("inf")
            by_cls_compat: Dict[str, Dict[str, Any]] = {}
            for c in loc_compat:
                Rc, tc = np.asarray(c["R"], dtype=np.float64), np.asarray(c["t"], dtype=np.float64)
                I_m = debye_scattering(np.vstack([P, apply_pose(R_loc, Rc, tc)]), weights_all, Q_WORK, SIGMA_WORK_FF)
                fw = whitened_nuisance_fit(I_obs[:Q_WORK_N], I_m, Q_WORK, cov_work_obs)
                cls = str(c["equiv_class"])
                if cls not in by_cls_compat or fw["chi2"] < by_cls_compat[cls]["chi2"]:
                    by_cls_compat[cls] = {"chi2": fw["chi2"], "cand": c}
                if fw["chi2"] < best_work_chi2:
                    best_work_chi2 = fw["chi2"]
                    best_work_cls = cls

            legal_scram_classes = sorted(cls for cls in by_cls_compat.keys() if cls != best_work_cls)
            scram_legal = False
            scram_rec: Optional[Dict[str, Any]] = None
            scram_audit: Dict[str, Any] = {"legal": False, "source_loc_compat": False, "smoothness_ratio": None, "cov_frob_ratio": None, "accidental_true_source": None}
            if legal_scram_classes:
                chosen_scram_cls = legal_scram_classes[int(rng.integers(0, len(legal_scram_classes)))]
                scram_c = by_cls_compat[chosen_scram_cls]["cand"]
                sim_scram = _simulate_hetero_scattering_signal_and_obs(
                    rng, P, P_w, R_loc, R_w, np.asarray(scram_c["R"], dtype=np.float64), np.asarray(scram_c["t"], dtype=np.float64)
                )
                if float(np.max(np.abs(sim_scram["I_obs"][:Q_WORK_N] - I_obs[:Q_WORK_N]))) > 1e-6:
                    scram_legal = True
                    scram_rec = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": loc_rests, "I_full": sim_scram["I_obs"], "cov_work": sim_scram["cov_work_obs"]}
                    sm_orig = _curve_smoothness_norm(I_obs[:Q_WORK_N])
                    sm_scram = _curve_smoothness_norm(sim_scram["I_obs"][:Q_WORK_N])
                    cov_orig_n = float(np.linalg.norm(cov_work_obs, ord="fro"))
                    cov_scram_n = float(np.linalg.norm(sim_scram["cov_work_obs"], ord="fro"))
                    scram_audit = {
                        "legal": True,
                        "source_loc_compat": True,
                        "smoothness_ratio": round(sm_scram / max(sm_orig, 1e-12), 4),
                        "cov_frob_ratio": round(cov_scram_n / max(cov_orig_n, 1e-12), 4),
                        "accidental_true_source": (chosen_scram_cls == t_cls),
                    }
            if not scram_legal:
                scram_unident += 1

            sealed_rec = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": loc_rests, "I_full": I_obs, "cov_work": cov_work_obs}
            tk_loc, tk_jnt, tk_scr = f"G2_m_{idx:02d}_LOC", f"G2_m_{idx:02d}_JNT", f"G2_m_{idx:02d}_SCR"
            g2_tasks[tk_loc] = _serialize_0b2_blind(sealed_rec, include_scattering=False)
            g2_tasks[tk_jnt] = _serialize_0b2_blind(sealed_rec, include_scattering=True)
            if scram_legal and scram_rec is not None:
                g2_tasks[tk_scr] = _serialize_0b2_blind(scram_rec, include_scattering=True)
            g2_meta.append({
                "idx": idx, "attempts": pa, "equal_rg": want_equal_rg, "P": P, "R_loc": R_loc, "weights_all": weights_all,
                "R_t": R_t, "t_t": t_t, "t_cls": t_cls, "I_hold_obs": I_obs[Q_WORK_N:],
                "delta_pair_noisefree": round(min_sep_nf, 6), "chi2_gap_noisefree": round(min_chi2_gap_nf, 6),
                "scram_audit": scram_audit, "tk_loc": tk_loc, "tk_jnt": tk_jnt, "tk_scr": tk_scr if scram_legal else None,
            })
            built = True

    # ---- Gate 0B-2 Mandatory Counterexamples (5 explicit families!) ----
    rng_ce = np.random.default_rng(derive_seed(ns, "0b2", "ce_v2"))
    oxy = build_coplanar_oxy_counterexample(h=0.4 * SCALE_L, L=SCALE_L)
    cands_oxy, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(oxy["R_pos"], oxy["t_pos"], "p"), (oxy["R_neg"], oxy["t_neg"], "n")], t_box=G2_DRAW_T_BOX)
    w_oxy = np.ones(3, dtype=np.float64)
    I_oxy_p = debye_scattering(np.vstack([oxy["P"], apply_pose(oxy["R_local"], oxy["R_pos"], oxy["t_pos"])]), np.concatenate([w_oxy, w_oxy]), Q_FULL, SIGMA_WORK_FF)
    I_oxy_n = debye_scattering(np.vstack([oxy["P"], apply_pose(oxy["R_local"], oxy["R_neg"], oxy["t_neg"])]), np.concatenate([w_oxy, w_oxy]), Q_FULL, SIGMA_WORK_FF)
    if float(np.max(np.abs(I_oxy_p - I_oxy_n))) >= 1e-12:
        raise RuntimeError("ERR_OXY_SCAT_NOT_IDENTICAL")

    g2_tasks["G2_ce1_oxy_twin"] = {
        "task": "gate0b2_scat", "P_coords": oxy["P"].tolist(), "P_weights": w_oxy.tolist(), "R_local_coords": oxy["R_local"].tolist(), "R_weights": w_oxy.tolist(),
        "scale_L": SCALE_L, "candidates": cands_oxy, "loc_restraints": oxy["restraints"],
        "q_work": Q_WORK.tolist(), "I_work": I_oxy_p[:Q_WORK_N].tolist(), "cov_work": build_ar1_cov(I_oxy_p[:Q_WORK_N]).tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
    }

    P_cm, R_cm = gen_nondegenerate_phantom(rng_ce)
    P_w_cm = np.ones(P_cm.shape[0], dtype=np.float64)
    R_w_cm_zero = np.zeros(R_cm.shape[0], dtype=np.float64)
    R_cm1 = random_so3(rng_ce)
    t_cm1 = np.array([0.4 * SCALE_L, 0.2 * SCALE_L, -0.3 * SCALE_L])
    R_cm2 = axis_angle_to_so3([0.0, 1.0, 0.0], math.pi * 0.7) @ R_cm1
    cands_cm, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(R_cm1, t_cm1, "cm1"), (R_cm2, t_cm1.copy(), "cm2")], t_box=G2_DRAW_T_BOX)
    sim_cm = _simulate_hetero_scattering_signal_and_obs(rng_ce, P_cm, P_w_cm, R_cm, R_w_cm_zero, R_cm1, t_cm1)
    g2_tasks["G2_ce2_contrast_matched"] = {
        "task": "gate0b2_scat", "P_coords": P_cm.tolist(), "P_weights": P_w_cm.tolist(), "R_local_coords": R_cm.tolist(), "R_weights": R_w_cm_zero.tolist(),
        "scale_L": SCALE_L, "candidates": cands_cm, "loc_restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}],
        "q_work": Q_WORK.tolist(), "I_work": sim_cm["I_obs"][:Q_WORK_N].tolist(), "cov_work": sim_cm["cov_work_obs"].tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
    }

    R_w_tiny = np.full(R_cm.shape[0], 0.004, dtype=np.float64)
    sim_nd = _simulate_hetero_scattering_signal_and_obs(rng_ce, P_cm, P_w_cm, R_cm, R_w_tiny, R_cm1, t_cm1)
    g2_tasks["G2_ce3_near_deg"] = {
        "task": "gate0b2_scat", "P_coords": P_cm.tolist(), "P_weights": P_w_cm.tolist(), "R_local_coords": R_cm.tolist(), "R_weights": R_w_tiny.tolist(),
        "scale_L": SCALE_L, "candidates": cands_cm, "loc_restraints": [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}],
        "q_work": Q_WORK.tolist(), "I_work": sim_nd["I_obs"][:Q_WORK_N].tolist(), "cov_work": sim_nd["cov_work_obs"].tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
    }

    I_inf = I_oxy_p[:Q_WORK_N] * (1.0 + 0.55 * np.sin(10.0 * Q_WORK))
    g2_tasks["G2_ce4_infeas_multi"] = {
        "task": "gate0b2_scat", "P_coords": oxy["P"].tolist(), "P_weights": w_oxy.tolist(), "R_local_coords": oxy["R_local"].tolist(), "R_weights": w_oxy.tolist(),
        "scale_L": SCALE_L, "candidates": cands_oxy, "loc_restraints": oxy["restraints"],
        "q_work": Q_WORK.tolist(), "I_work": I_inf.tolist(), "cov_work": build_ar1_cov(I_oxy_p[:Q_WORK_N]).tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
    }

    # (5) NEW closing Codex #1 §373.3 #2 W697-707: 1 loc-compatible class + infeasible scattering MUST REFUSE!
    rests_1cls = [
        {"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P_cm, R_cm, R_cm1, t_cm1), "tol": 1e-4 * SCALE_L}
        for k in range(6)
    ]
    I_cm_unit = debye_scattering(np.vstack([P_cm, apply_pose(R_cm, R_cm1, t_cm1)]), np.ones(P_cm.shape[0] + R_cm.shape[0]), Q_WORK, SIGMA_WORK_FF)
    I_cm_corrupt = I_cm_unit * (1.0 + 0.65 * np.sin(12.0 * Q_WORK))
    g2_tasks["G2_ce5_single_loc_infeas_scat"] = {
        "task": "gate0b2_scat", "P_coords": P_cm.tolist(), "P_weights": P_w_cm.tolist(), "R_local_coords": R_cm.tolist(), "R_weights": np.ones(R_cm.shape[0]).tolist(),
        "scale_L": SCALE_L, "candidates": cands_cm, "loc_restraints": rests_1cls,
        "q_work": Q_WORK.tolist(), "I_work": I_cm_corrupt.tolist(), "cov_work": build_ar1_cov(I_cm_unit).tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
    }

    # Execute ALL Gate 0B-2 tasks in shuffled isolated single-problem subprocesses!
    g2_res = _run_shuffled_isolated_tasks(np.random.default_rng(derive_seed(ns, "0b2", "G2_shuffle")), g2_tasks)

    # Adjudicate Gate 0B-2 + ONE-SHOT FROZEN-PARAMETER HELD-OUT q_hold RESIDUAL (ZERO refitting on q_hold!)
    g2_records = []
    loc_vec, jnt_vec, scr_vec = [], [], []
    hold_valid_vals: List[float] = []
    hold_undefined_count = 0
    for m in g2_meta:
        rl = g2_res[m["tk_loc"]]["deterministic_result"]
        rj = g2_res[m["tk_jnt"]]["deterministic_result"]
        sc_l = _verify_and_score_pose_output(rl, m["R_t"], m["t_t"])
        sc_j = _verify_and_score_pose_output(rj, m["R_t"], m["t_t"])
        if m["tk_scr"] is not None:
            rs = g2_res[m["tk_scr"]]["deterministic_result"]
            sc_s = _verify_and_score_pose_output(rs, m["R_t"], m["t_t"])
            scr_hit: Optional[int] = sc_s["hit"]
            scr_status = rs["status"]
            scr_chi2 = rs.get("chi2_per_dof")
        else:
            scr_hit = None
            scr_status = "UNIDENTIFIED"
            scr_chi2 = None

        loc_vec.append(sc_l["hit"])
        jnt_vec.append(sc_j["hit"])
        scr_vec.append(scr_hit)

        # Secondary verifier-only q_hold ONE-SHOT residual using FROZEN working (alpha, beta0, beta1)
        # and FROZEN model-predicted covariance `build_ar1_cov(I_hold_pred)` (NEVER touching I_hold_obs for cov or fit!)
        q_hold_chi2_pt: Optional[float] = None
        q_hold_undef_reason: Optional[str] = None
        if rj["status"] == "UNIQUE_POSE" and rj["R"] is not None:
            I_hold_mod = debye_scattering(np.vstack([m["P"], apply_pose(m["R_loc"], np.asarray(rj["R"]), np.asarray(rj["t"]))]), m["weights_all"], Q_HOLD, SIGMA_WORK_FF)
            I_hold_pred = float(rj["fitted_alpha"]) * I_hold_mod + float(rj["fitted_beta0"]) + float(rj["fitted_beta1"]) * Q_HOLD
            cov_hold_frozen = build_ar1_cov(I_hold_pred, rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
            L_h = np.linalg.cholesky(cov_hold_frozen)
            z_h = np.linalg.solve(L_h, m["I_hold_obs"] - I_hold_pred)
            q_hold_chi2_pt = round(float(np.dot(z_h, z_h)) / float(len(Q_HOLD)), 6)  # dof = 12 (0 params fitted on q_hold!)
            hold_valid_vals.append(q_hold_chi2_pt)
        else:
            hold_undefined_count += 1
            q_hold_undef_reason = str(rj["status"])

        g2_records.append({
            "idx": m["idx"], "attempts": m["attempts"], "equal_rg": m["equal_rg"],
            "cert_noisefree_delta_pair": m["delta_pair_noisefree"], "cert_noisefree_chi2_gap": m["chi2_gap_noisefree"],
            "S_loc": {"status": rl["status"], "hit": sc_l["hit"], "budget": rl["budget"]},
            "Joint": {
                "status": rj["status"], "hit": sc_j["hit"], "chi2_per_dof": rj.get("chi2_per_dof"),
                "dof_work": rj.get("dof_work"), "nuisance_active_set": rj.get("nuisance_active_set"),
                "delta_pair": rj.get("delta_pair"), "chi2_gap": rj.get("chi2_gap"),
                "weak_subspace_jacobian_audit": rj.get("weak_subspace_jacobian_audit"),
                "budget": rj["budget"], "traj_sha": rj["trajectory_digest"],
            },
            "S_loc_plus_scram": {"status": scr_status, "hit": scr_hit, "chi2_per_dof": scr_chi2, "control_audit": m["scram_audit"]},
            "secondary_qhold_frozen_oneshot_chi2_per_pt": q_hold_chi2_pt,
            "secondary_qhold_undefined_reason": q_hold_undef_reason,
        })

    h_g2_loc = sum(loc_vec)
    h_g2_joint = sum(jnt_vec)
    h_g2_scram = sum(x for x in scr_vec if x is not None)
    h_g2_eqrg = sum(r["Joint"]["hit"] for r in g2_records if r["equal_rg"])
    pair_vs_loc = _paired_comparison_stats(jnt_vec, loc_vec)
    pair_vs_scr = _paired_comparison_stats(jnt_vec, scr_vec)

    ce1 = g2_res["G2_ce1_oxy_twin"]["deterministic_result"]
    ce2 = g2_res["G2_ce2_contrast_matched"]["deterministic_result"]
    ce3 = g2_res["G2_ce3_near_deg"]["deterministic_result"]
    ce4 = g2_res["G2_ce4_infeas_multi"]["deterministic_result"]
    ce5 = g2_res["G2_ce5_single_loc_infeas_scat"]["deterministic_result"]

    ce_g2 = {
        "oxy_exact_twin": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce1["status"], "delta_pair": ce1.get("delta_pair")},
        "contrast_matched_2ab_IPR_zero": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce2["status"], "weak_jac_s_max": ce2["weak_subspace_jacobian_audit"]["proj_weak_s_max"]},
        "near_degenerate_alias": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce3["status"], "delta_pair": ce3.get("delta_pair")},
        "infeasible_curve_multiclass": {"n": 1, "expected": "REFUSED_INFEASIBLE", "status": ce4["status"], "chi2_per_dof": ce4.get("chi2_per_dof")},
        "single_loc_class_infeasible_scat": {"n": 1, "expected": "REFUSED_INFEASIBLE", "status": ce5["status"], "chi2_per_dof": ce5.get("chi2_per_dof")},
    }
    g2_ce_pass = (
        ce1["status"] == "AMBIGUOUS_MULTI_CLASS" and float(ce1.get("delta_pair", 999.0)) <= 1e-9
        and ce2["status"] == "AMBIGUOUS_MULTI_CLASS" and float(ce2["weak_subspace_jacobian_audit"]["proj_weak_s_max"]) <= 1e-9
        and ce3["status"] == "AMBIGUOUS_MULTI_CLASS" and (0.0 < float(ce3.get("delta_pair", 999.0)) <= 2.0)
        and ce4["status"] == "REFUSED_INFEASIBLE" and float(ce4.get("chi2_per_dof", 0.0)) > TAU_INFEAS_CHI2_DOF
        and ce5["status"] == "REFUSED_INFEASIBLE" and float(ce5.get("chi2_per_dof", 0.0)) > TAU_INFEAS_CHI2_DOF
    )
    g2_pass = (
        (not cap_exhausted)
        and (len(g2_records) == 20)
        and (h_g2_joint >= 16)
        and (pair_vs_loc["net"] is not None and pair_vs_loc["net"] >= 4)
        and (pair_vs_scr["net"] is not None and pair_vs_scr["net"] >= 4)
        and (scram_unident == 0)
        and g2_ce_pass
    )
    return {
        "main_20": {
            "n_planned": 20, "n_accepted": len(g2_records), "effective_denominator": 20,
            "generation_log": {"attempted": gen_attempts, "accepted": len(g2_records), "rejected_total": gen_attempts - len(g2_records), "rejection_reasons": g2_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G2, "cap_exhausted": cap_exhausted},
            "certificate_semantics": "noise_free_relative_pairwise_separation_under_prelocked_gaussian_AR1_model",
            "n_equal_rg_problems": sum(1 for r in g2_records if r["equal_rg"]),
            "equal_rg_joint_hits": h_g2_eqrg,
            "S_loc_alone_hits": h_g2_loc, "Joint_hits": h_g2_joint, "S_loc_plus_scram_hits": h_g2_scram,
            "paired_Joint_vs_S_loc": pair_vs_loc,
            "paired_Joint_vs_S_loc_plus_scram": pair_vs_scr,
            "scram_unidentified_count": scram_unident,
            "scram_status_hist": {
                "UNIQUE_POSE": sum(1 for r in g2_records if r["S_loc_plus_scram"]["status"] == "UNIQUE_POSE"),
                "AMBIGUOUS_MULTI_CLASS": sum(1 for r in g2_records if r["S_loc_plus_scram"]["status"] == "AMBIGUOUS_MULTI_CLASS"),
                "REFUSED_INFEASIBLE": sum(1 for r in g2_records if r["S_loc_plus_scram"]["status"] == "REFUSED_INFEASIBLE"),
                "UNIDENTIFIED": sum(1 for r in g2_records if r["S_loc_plus_scram"]["status"] == "UNIDENTIFIED"),
            },
            "min_proj_weak_s_max_on_joint": min((float(r["Joint"]["weak_subspace_jacobian_audit"]["proj_weak_s_max"]) for r in g2_records), default=None),
            "secondary_qhold_diagnostic": {
                "dof_per_problem": len(Q_HOLD),
                "frozen_working_params_zero_qhold_refit": True,
                "ar1_adjacent_bin_rho": SCAT_RHO_AR1,
                "n_valid": len(hold_valid_vals),
                "n_undefined": hold_undefined_count,
                "mean_chi2_per_pt_over_valid": round(float(np.mean(hold_valid_vals)), 6) if hold_valid_vals else None,
                "undefined_reason": ("NO_VALID_UNIQUE_JOINTS" if not hold_valid_vals else None),
            },
            "problems": g2_records,
        },
        "counterexamples": {"cases": ce_g2, "pass": g2_ce_pass},
        "overall_pass": g2_pass,
    }


# ============================================================================
# Gate 0B-3: Active Minimal Additional Reading Disambiguation
# ============================================================================

def verify_and_adjudicate_0b3_branch_response(
    dec: Dict[str, Any],
    *,
    expected_pid: str,
    expected_commit_sha: str,
    sealed_cand_ivs: Dict[str, Tuple[Fraction, Fraction]],
    sealed_cand_to_class: Dict[str, str],
    y_rat: Fraction,
    true_world_class: Optional[str],
) -> Dict[str, Any]:
    """
    INDEPENDENT VERIFIER full re-check of a single worker decode response (closing Codex #1 §373.4 #4!):
    Never trusts returned status or labels; recomputes exact C_d(y) and exact_decoder_decision(C_d(y))
    independently from sealed intervals and flags EVERY possible violation or forgery!
    """
    true_C = compatible_classes_for_y_exact(sealed_cand_ivs, sealed_cand_to_class, y_rat)
    expected_dec = exact_decoder_decision(true_C)
    ret_status = str(dec.get("status"))
    ret_sel = dec.get("selected_class")
    ret_cc = sorted(str(x) for x in (dec.get("compatible_classes") or []))
    pid_ok = (str(dec.get("committed_probe_id")) == expected_pid)
    sha_ok = (str(dec.get("commit_sha256")) == expected_commit_sha)

    status_ok = (ret_status == expected_dec["status"])
    sel_ok = (ret_sel == expected_dec["selected_class"])
    cc_ok = (ret_cc == true_C)
    exact_match = pid_ok and sha_ok and status_ok and sel_ok and cc_ok

    empty_accepted = int(len(true_C) == 0 and ret_status != "REFUSED_INFEASIBLE")
    single_class_abstained = int(len(true_C) == 1 and ret_status != "UNIQUE_CLASS")
    multi_class_unique = int(len(true_C) > 1 and ret_status == "UNIQUE_CLASS")
    dropped_compat = int(not cc_ok)
    wrong_unique = 0
    true_eliminated = 0
    if true_world_class is not None:
        if ret_status == "UNIQUE_CLASS" and (ret_sel != true_world_class or len(true_C) != 1):
            wrong_unique = 1
        if ret_status == "UNIQUE_CLASS":
            if ret_sel != true_world_class:
                true_eliminated = 1
        else:
            if true_world_class not in ret_cc:
                true_eliminated = 1
    else:
        if multi_class_unique or (len(true_C) == 0 and ret_status == "UNIQUE_CLASS"):
            wrong_unique = 1

    ok_world = int(exact_match and ret_status == "UNIQUE_CLASS" and (true_world_class is None or ret_sel == true_world_class))
    return {
        "exact_match": exact_match,
        "ok_world": ok_world,
        "true_C_len": len(true_C),
        "ret_status": ret_status,
        "abstained": int(ret_status != "UNIQUE_CLASS"),
        "wrong_unique": wrong_unique,
        "true_eliminated": true_eliminated,
        "empty_accepted": empty_accepted,
        "single_class_abstained": single_class_abstained,
        "multi_class_unique": multi_class_unique,
        "dropped_compatible_class": dropped_compat,
    }


def _eval_0b3_probe_via_isolated_worker_branches(
    frozen_state: Dict[str, Any],
    sealed_cand_ivs: Dict[str, Tuple[Fraction, Fraction]],
    sealed_cand_to_class: Dict[str, str],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_allowed_iv: Tuple[Fraction, Fraction],
    world_neg_allowed_iv: Tuple[Fraction, Fraction],
    *,
    decoder_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluate universal quantifier H(d) = min(I^+(d), I^-(d)) by invoking the fresh isolated
    pure-Python nobody worker on EVERY exact rational endpoint AND EVERY exact rational
    open-segment midpoint intersecting world+ and world- allowed intervals, independently
    re-verifying C_d(y) and every hard-stop rule on EVERY single branch!
    """
    expected_pid = str(frozen_state["committed_probe_id"])
    expected_sha = sha256_canonical(frozen_state)
    all_ivs = list(sealed_cand_ivs.values()) + [world_pos_allowed_iv, world_neg_allowed_iv]
    test_pts = enumerate_interval_partition_exact(all_ivs)

    rem_hist: Dict[str, int] = {}
    totals = {
        "wrong_unique": 0, "true_eliminated": 0, "empty_accepted": 0,
        "single_class_abstained": 0, "multi_class_unique": 0,
        "dropped_compatible_class": 0, "abstentions": 0, "verifier_exact_match": True,
    }

    def _run_world(w_cls: str, w_iv: Tuple[Fraction, Fraction]) -> Tuple[int, int]:
        ok_all = 1
        n_chk = 0
        for tp in test_pts:
            y_rat = tp["y"]
            if point_in_closed_interval_exact(y_rat, w_iv):
                n_chk += 1
                req = {"task": "gate0b3_decode", "frozen_state": frozen_state, "y_obs": tp["y_rat"]}
                if decoder_fn is None:
                    dec = invoke_blind_worker(req)["deterministic_result"]
                else:
                    dec = decoder_fn(req)
                adj = verify_and_adjudicate_0b3_branch_response(
                    dec,
                    expected_pid=expected_pid,
                    expected_commit_sha=expected_sha,
                    sealed_cand_ivs=sealed_cand_ivs,
                    sealed_cand_to_class=sealed_cand_to_class,
                    y_rat=y_rat,
                    true_world_class=w_cls,
                )
                rk = str(adj["true_C_len"])
                rem_hist[rk] = rem_hist.get(rk, 0) + 1
                if not adj["exact_match"]:
                    totals["verifier_exact_match"] = False
                if adj["ok_world"] == 0:
                    ok_all = 0
                for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class"):
                    totals[k_cnt] += adj[k_cnt]
                totals["abstentions"] += adj["abstained"]
        if n_chk == 0:
            ok_all = 0
        return ok_all, n_chk

    i_pos, n_p = _run_world(world_pos_class, world_pos_allowed_iv)
    i_neg, n_n = _run_world(world_neg_class, world_neg_allowed_iv)
    return {
        "I_pos": i_pos, "I_neg": i_neg, "H": min(i_pos, i_neg),
        "n_pts_pos": n_p, "n_pts_neg": n_n,
        "remaining_class_count_dist": rem_hist,
        **totals,
    }


def _gen_0b3_dual_world_problem_truth_independent(
    rng: np.random.Generator,
    *,
    hetero: bool,
    stratum: str,
    catalog_size: int = 8,
    max_attempts: int = MAX_ATTEMPTS_PER_PROBLEM_G3,
) -> Tuple[Optional[Dict[str, Any]], int, Dict[str, int]]:
    """
    Construct a 4-class pre-query-compatible dual-world problem with a SINGLE truth-independent
    whole-catalog generator (zero per-probe stitching!):
      - All 4 candidate poses lie on the EXACT sphere ||t|| = h AND the plane x + y = 0:
          W_POS = (0, 0, +h), W_NEG = (0, 0, -h),
          W_C3  = (+h/sqrt(2), -h/sqrt(2), 0), W_C4 = (-h/sqrt(2), +h/sqrt(2), 0).
        Hence ALL FOUR classes satisfy:
          (a) pre-query OO restraint ||t|| == h (exact 0.0 violation!),
          (b) ctrl_repeat (OO re-measurement): identical distance h across all 4 classes,
          (c) ctrl_zero ((L, L, 0) <-> O): identical distance sqrt(2L^2 + h^2) across all 4 classes,
          (d) pairwise disjoint separation >= sqrt(2) h >= 0.45 L > 0.2 L!
      - Primary certificate, I^w, H_i, p_i, and ALL controls use the FULL certified rational
        interval I_work(c_w, d) = [max(0, d_nom - 4/5), d_nom + 4/5].
      - Secondary hetero sub-interval I_hetero(w, d) = [max(0, d_nom + delta_fwd - 3/5), d_nom + delta_fwd + 3/5]
        (|delta_fwd| <= 1/5, shared delta_fwd on invariant external controls so conditional support is identical!)
        is verified strictly contained in I_work and reported separately!
      - Whole 8-probe catalog is drawn i.i.d. from ONE truth-independent distribution:
          * stratum in ('main_pi_quarter_to_3quarter', 'prob_stress'): uniform spherical shell S^2 x U[0.6L, 1.3L],
            accepted as a whole catalog iff 1/4 <= p_i <= 3/4 AND min_d w_max(d) == 1;
          * stratum == 'pi1_sanity': pre-locked polar-cap sanity stratum |u_z| in [0.90, 0.99], r in [0.6L, 1.3L],
            accepted iff p_i == 1.0.
    """
    L = SCALE_L
    P_pre = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    R_pre = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    rej: Dict[str, int] = {}

    for attempt in range(1, max_attempts + 1):
        h = float(rng.uniform(0.32 * L, 0.62 * L))
        s2 = math.sqrt(2.0)
        pos_pos = np.array([0.0, 0.0, h], dtype=np.float64)
        pos_neg = np.array([0.0, 0.0, -h], dtype=np.float64)
        pos_c3 = np.array([h / s2, -h / s2, 0.0], dtype=np.float64)
        pos_c4 = np.array([-h / s2, h / s2, 0.0], dtype=np.float64)

        pre_query_restraints = [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": h, "tol": float(B_WORK_0B3_RAT)}]
        raw_cands = [("W_POS", pos_pos), ("W_NEG", pos_neg), ("W_C3", pos_c3), ("W_C4", pos_c4)]

        # Explicitly verify ALL 4 classes satisfy 100% of pre-query restraints AND are pairwise disjoint!
        for _, pt in raw_cands:
            mv = max(restraint_violation(r, P_pre, R_pre, np.eye(3), pt) for r in pre_query_restraints)
            if mv > FEAS_EPS:
                raise HardStopError("ERR_0B3_CAND_NOT_PREQUERY_COMPAT", {"mv": mv})
        for i in range(4):
            for j in range(i + 1, 4):
                if not poses_disjoint_under_symmetry(np.eye(3), raw_cands[i][1], np.eye(3), raw_cands[j][1], sep_t=DUAL_SEP_T, sep_deg=DUAL_SEP_DEG):
                    raise HardStopError("ERR_0B3_CANDS_NOT_DISJOINT", {"i": i, "j": j})

        perm_c = rng.permutation(4)
        cls_perm = rng.permutation(4)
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

        def _make_probe_record(anchor: np.ndarray, *, shared_shift_for_invariant: bool = False) -> Dict[str, Any]:
            c_ivs_rat: Dict[str, Tuple[Fraction, Fraction]] = {}
            c_ivs_str: Dict[str, List[str]] = {}
            for cid, pt in sorted(cid_to_pos.items()):
                d_rat = float_to_quantized_rat(float(np.linalg.norm(pt - anchor)))
                iv = (max(Fraction(0), d_rat - B_WORK_0B3_RAT), d_rat + B_WORK_0B3_RAT)
                c_ivs_rat[cid] = iv
                c_ivs_str[cid] = [rat_to_str(iv[0]), rat_to_str(iv[1])]

            # PRIMARY allowed world intervals: FULL certified I_work(c_w, d)!
            w_pos_full = c_ivs_rat[role_to_cid["W_POS"]]
            w_neg_full = c_ivs_rat[role_to_cid["W_NEG"]]

            # SECONDARY heterogeneous physical sub-interval (strictly subset of full I_work!)
            if hetero:
                if shared_shift_for_invariant:
                    sh = float_to_quantized_rat(float(rng.uniform(-float(DELTA_FWD_0B3_RAT), float(DELTA_FWD_0B3_RAT))))
                    sh_p, sh_n = sh, sh
                else:
                    sh_p = float_to_quantized_rat(float(rng.uniform(-float(DELTA_FWD_0B3_RAT), float(DELTA_FWD_0B3_RAT))))
                    sh_n = float_to_quantized_rat(float(rng.uniform(-float(DELTA_FWD_0B3_RAT), float(DELTA_FWD_0B3_RAT))))
                dp_nom = float_to_quantized_rat(float(np.linalg.norm(pos_pos - anchor)))
                dn_nom = float_to_quantized_rat(float(np.linalg.norm(pos_neg - anchor)))
                w_pos_het = (max(Fraction(0), dp_nom + sh_p - B_MEAS_HETERO_0B3_RAT), max(Fraction(0), dp_nom + sh_p) + B_MEAS_HETERO_0B3_RAT)
                w_neg_het = (max(Fraction(0), dn_nom + sh_n - B_MEAS_HETERO_0B3_RAT), max(Fraction(0), dn_nom + sh_n) + B_MEAS_HETERO_0B3_RAT)
                if not (w_pos_het[0] >= w_pos_full[0] and w_pos_het[1] <= w_pos_full[1] and w_neg_het[0] >= w_neg_full[0] and w_neg_het[1] <= w_neg_full[1]):
                    raise HardStopError("ERR_0B3_HETERO_NOT_SUBSET_OF_FULL", {})
            else:
                w_pos_het = w_pos_full
                w_neg_het = w_neg_full

            chk_full = exact_universal_robust_check_for_probe(
                c_ivs_rat, cand_to_class, role_to_cls["W_POS"], role_to_cls["W_NEG"], w_pos_full, w_neg_full
            )
            chk_het = exact_universal_robust_check_for_probe(
                c_ivs_rat, cand_to_class, role_to_cls["W_POS"], role_to_cls["W_NEG"], w_pos_het, w_neg_het
            )
            blind_m = worst_case_surviving_classes_blind_exact(c_ivs_rat, cand_to_class)
            return {
                "anchor": anchor.tolist(),
                "unit_cost": 1.0,
                "cand_intervals_rat": c_ivs_rat,
                "cand_intervals_str": c_ivs_str,
                "world_pos_full_iv": w_pos_full,
                "world_neg_full_iv": w_neg_full,
                "world_pos_het_iv": w_pos_het,
                "world_neg_het_iv": w_neg_het,
                "ideal_H_full": chk_full["H"],
                "ideal_H_het_sub": chk_het["H"],
                "blind_w_max": blind_m["w_max"],
            }

        # External controls (strictly OUTSIDE D_i, identical conditional support across W_POS and W_NEG!)
        ctrl_zero = _make_probe_record(np.array([L, L, 0.0], dtype=np.float64), shared_shift_for_invariant=True)
        ctrl_repeat = _make_probe_record(np.array([0.0, 0.0, 0.0], dtype=np.float64), shared_shift_for_invariant=True)
        if not (
            ctrl_zero["world_pos_full_iv"] == ctrl_zero["world_neg_full_iv"]
            and ctrl_zero["world_pos_het_iv"] == ctrl_zero["world_neg_het_iv"]
            and ctrl_repeat["world_pos_full_iv"] == ctrl_repeat["world_neg_full_iv"]
            and ctrl_repeat["world_pos_het_iv"] == ctrl_repeat["world_neg_het_iv"]
            and ctrl_zero["ideal_H_full"] == 0 and ctrl_repeat["ideal_H_full"] == 0
        ):
            raise HardStopError("ERR_0B3_EXT_CTRL_SUPPORT_MISMATCH", {})

        # Draw whole catalog D_i (|D_i| = catalog_size) from ONE truth-independent distribution
        cat_recs: List[Dict[str, Any]] = []
        seen_sigs = set()
        dup_found = False
        for _ in range(catalog_size):
            if stratum == "pi1_sanity":
                uz = (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.90, 0.99))
                r_xy = math.sqrt(max(0.0, 1.0 - uz * uz))
                az = float(rng.uniform(0.0, 2.0 * math.pi))
                u_dir = np.array([r_xy * math.cos(az), r_xy * math.sin(az), uz], dtype=np.float64)
            else:
                u_dir = rng.normal(size=3)
                u_dir = u_dir / float(np.linalg.norm(u_dir))
            rad = float(rng.uniform(0.6 * L, 1.3 * L))
            rec = _make_probe_record(rad * u_dir, shared_shift_for_invariant=False)
            sig = tuple(rec["cand_intervals_str"][c["cid"]][0] for c in compat_candidates)
            if sig in seen_sigs:
                dup_found = True
                break
            seen_sigs.add(sig)
            cat_recs.append(rec)

        if dup_found:
            rej["DUPLICATE_PROBE_IN_CATALOG"] = rej.get("DUPLICATE_PROBE_IN_CATALOG", 0) + 1
            continue

        n_solv = sum(r["ideal_H_full"] for r in cat_recs)
        p_i = n_solv / float(catalog_size)
        min_w_max = min(r["blind_w_max"] for r in cat_recs)

        if stratum == "pi1_sanity":
            if n_solv != catalog_size:
                rej["PI_NOT_1"] = rej.get("PI_NOT_1", 0) + 1
                continue
        else:
            if p_i < 0.25:
                rej["PI_TOO_LOW"] = rej.get("PI_TOO_LOW", 0) + 1
                continue
            if p_i > 0.75:
                rej["PI_TOO_HIGH"] = rej.get("PI_TOO_HIGH", 0) + 1
                continue
            if min_w_max > 1:
                rej["NO_FULL_CLASS_RESOLVING_PROBE"] = rej.get("NO_FULL_CLASS_RESOLVING_PROBE", 0) + 1
                continue

        # Assign truth-independent physical priority_rank BEFORE relabeling probe IDs!
        prio_perm = rng.permutation(catalog_size)
        id_perm = rng.permutation(catalog_size)
        blind_catalog = []
        sealed_catalog = {}
        for new_i, old_i in enumerate(id_perm):
            pid = f"probe_{new_i:02d}"
            rec = cat_recs[int(old_i)]
            blind_catalog.append({
                "probe_id": pid,
                "priority_rank": int(prio_perm[int(old_i)]),
                "cand_intervals": rec["cand_intervals_str"],
            })
            sealed_catalog[pid] = rec

        return {
            "compat_candidates": compat_candidates,
            "cand_to_class": cand_to_class,
            "blind_catalog": blind_catalog,
            "sealed_catalog": sealed_catalog,
            "ctrl_zero": ctrl_zero,
            "ctrl_repeat": ctrl_repeat,
            "world_pos_class": role_to_cls["W_POS"],
            "world_neg_class": role_to_cls["W_NEG"],
            "dual_world_sep_t": float(2.0 * h),
            "n_solving": n_solv,
            "p_i": p_i,
            "pre_query_all_compat": True,
        }, attempt, rej

    return None, max_attempts, rej


def adjudicate_gate0b3_book_stats(
    n_prob: int,
    sum_H_active: int,
    sum_H_zero: int,
    sum_H_repeat: int,
    sum_E_H_rand_emp: float,
    sum_p_i: float,
    pi_min: float,
    pi_max: float,
    hard_stop_totals: Dict[str, int],
    all_verifier_exact: bool,
    *,
    is_analytical: bool = False,
    is_pi1: bool = False,
) -> Dict[str, Any]:
    """Single canonical Gate 0B-3 book adjudication function (shared by live run & anti-gaming/rogue UTs!)."""
    net_zero = float(sum_H_active - sum_H_zero)
    net_repeat = float(sum_H_active - sum_H_repeat)
    net_rand_emp = float(sum_H_active) - sum_E_H_rand_emp
    net_vs_pi = float(sum_H_active) - sum_p_i

    zero_hard_stops = (
        all_verifier_exact
        and hard_stop_totals["wrong_unique"] == 0
        and hard_stop_totals["true_eliminated"] == 0
        and hard_stop_totals["empty_accepted"] == 0
        and hard_stop_totals["single_class_abstained"] == 0
        and hard_stop_totals["multi_class_unique"] == 0
        and hard_stop_totals["dropped_compatible_class"] == 0
    )

    if is_pi1:
        passed = (
            zero_hard_stops
            and sum_H_active == n_prob
            and abs(sum_p_i - float(n_prob)) < 1e-12
            and abs(sum_E_H_rand_emp - sum_p_i) < 1e-12
            and sum_H_zero == 0
            and sum_H_repeat == 0
        )
    elif is_analytical:
        passed = (
            zero_hard_stops
            and sum_H_active == n_prob
            and (0.25 * n_prob <= sum_p_i <= 0.75 * n_prob)
            and abs(sum_E_H_rand_emp - sum_p_i) < 1e-12
        )
    else:
        passed = (
            zero_hard_stops
            and (0.25 * n_prob <= sum_p_i <= 0.75 * n_prob)
            and (0.25 <= pi_min and pi_max <= 0.75)
            and abs(sum_E_H_rand_emp - sum_p_i) < 1e-12
            and sum_H_active >= 16
            and net_zero >= 4.0
            and net_repeat >= 4.0
            and net_rand_emp >= 4.0
            and net_vs_pi >= 4.0
        )
    return {
        "passed": passed,
        "zero_hard_stops": zero_hard_stops,
        "net_vs_zero": net_zero,
        "net_vs_repeat": net_repeat,
        "net_vs_rand_empirical": net_rand_emp,
        "net_vs_sum_p_i": net_vs_pi,
    }


def run_gate0b3(ns: str) -> Dict[str, Any]:
    def _merge_hist(dst: Dict[str, int], src: Dict[str, int]) -> None:
        for k, v in src.items():
            dst[k] = dst.get(k, 0) + v

    def _run_book(book_tag: str, n_prob: int, hetero: bool, stratum: str, *, is_analytical: bool = False, is_pi1: bool = False) -> Dict[str, Any]:
        sum_H_active = sum_I_pos = sum_I_neg = sum_H_zero = sum_H_repeat = 0
        sum_E_H_rand_emp = 0.0
        sum_p_i = 0.0
        sum_H_het_sub = 0
        total_attempts = 0
        rej_all: Dict[str, int] = {}
        cap_exhausted = False
        pi_list, seps = [], []
        prob_records = []

        arm_totals = {
            arm: {
                "wrong_unique": 0, "true_eliminated": 0, "empty_accepted": 0,
                "single_class_abstained": 0, "multi_class_unique": 0,
                "dropped_compatible_class": 0, "abstentions": 0,
                "remaining_class_count_dist": {}, "all_verifier_exact": True,
            }
            for arm in ("active", "ctrl_zero", "ctrl_repeat", "ctrl_rand_all_probes")
        }

        for idx in range(n_prob):
            rng = np.random.default_rng(derive_seed(ns, "0b3", book_tag, idx))
            prob, att, rej = _gen_0b3_dual_world_problem_truth_independent(rng, hetero=hetero, stratum=stratum, catalog_size=8)
            total_attempts += att
            for rk, rv in rej.items():
                rej_all[rk] = rej_all.get(rk, 0) + rv
            if prob is None:
                cap_exhausted = True
                break

            pi_list.append(prob["p_i"])
            seps.append(prob["dual_world_sep_t"])
            sum_p_i += prob["p_i"]

            # 1. Active blind commitment + full isolated branch verification
            com = invoke_blind_worker(_serialize_0b3_commit_blind(prob))["deterministic_result"]
            d_star = com["committed_probe_id"]
            fs_act = com["frozen_state"]
            rec_star = prob["sealed_catalog"][d_star]
            ev_act = _eval_0b3_probe_via_isolated_worker_branches(
                fs_act, rec_star["cand_intervals_rat"], prob["cand_to_class"],
                prob["world_pos_class"], prob["world_neg_class"],
                rec_star["world_pos_full_iv"], rec_star["world_neg_full_iv"],
            )
            sum_H_active += ev_act["H"]
            sum_I_pos += ev_act["I_pos"]
            sum_I_neg += ev_act["I_neg"]
            sum_H_het_sub += rec_star["ideal_H_het_sub"]
            for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class", "abstentions"):
                arm_totals["active"][k_cnt] += ev_act[k_cnt]
            _merge_hist(arm_totals["active"]["remaining_class_count_dist"], ev_act["remaining_class_count_dist"])
            arm_totals["active"]["all_verifier_exact"] = arm_totals["active"]["all_verifier_exact"] and ev_act["verifier_exact_match"]

            # 2. External controls with STRICTLY ANONYMOUS probe IDs (ZERO revealing strings like 'ctrl_zero'!)
            ext_ev: Dict[str, Dict[str, Any]] = {}
            for ctrl_key, anon_pid in (("ctrl_zero", "probe_00"), ("ctrl_repeat", "probe_00")):
                crec = prob[ctrl_key]
                fs_c = {
                    "committed_probe_id": anon_pid,
                    "compat_candidates": sorted(prob["compat_candidates"], key=lambda x: x["cid"]),
                    "cand_intervals": crec["cand_intervals_str"],
                }
                ev_c = _eval_0b3_probe_via_isolated_worker_branches(
                    fs_c, crec["cand_intervals_rat"], prob["cand_to_class"],
                    prob["world_pos_class"], prob["world_neg_class"],
                    crec["world_pos_full_iv"], crec["world_neg_full_iv"],
                )
                ext_ev[ctrl_key] = ev_c
                for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class", "abstentions"):
                    arm_totals[ctrl_key][k_cnt] += ev_c[k_cnt]
                _merge_hist(arm_totals[ctrl_key]["remaining_class_count_dist"], ev_c["remaining_class_count_dist"])
                arm_totals[ctrl_key]["all_verifier_exact"] = arm_totals[ctrl_key]["all_verifier_exact"] and ev_c["verifier_exact_match"]
            sum_H_zero += ext_ev["ctrl_zero"]["H"]
            sum_H_repeat += ext_ev["ctrl_repeat"]["H"]

            # 3. Full isolated worker evaluation for ALL 8 catalog probes of ctrl_rand (empirically proving E[H_DUT(rand)] == p_i!)
            rand_H_sum = 0
            for item in prob["blind_catalog"]:
                pid_r = item["probe_id"]
                rrec = prob["sealed_catalog"][pid_r]
                fs_r = {
                    "committed_probe_id": pid_r,
                    "compat_candidates": sorted(prob["compat_candidates"], key=lambda x: x["cid"]),
                    "cand_intervals": rrec["cand_intervals_str"],
                }
                ev_r = _eval_0b3_probe_via_isolated_worker_branches(
                    fs_r, rrec["cand_intervals_rat"], prob["cand_to_class"],
                    prob["world_pos_class"], prob["world_neg_class"],
                    rrec["world_pos_full_iv"], rrec["world_neg_full_iv"],
                )
                rand_H_sum += ev_r["H"]
                for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class", "abstentions"):
                    arm_totals["ctrl_rand_all_probes"][k_cnt] += ev_r[k_cnt]
                _merge_hist(arm_totals["ctrl_rand_all_probes"]["remaining_class_count_dist"], ev_r["remaining_class_count_dist"])
                arm_totals["ctrl_rand_all_probes"]["all_verifier_exact"] = arm_totals["ctrl_rand_all_probes"]["all_verifier_exact"] and ev_r["verifier_exact_match"]

            e_rand_i = rand_H_sum / float(len(prob["blind_catalog"]))
            sum_E_H_rand_emp += e_rand_i

            prob_records.append({
                "idx": idx, "attempts": att, "dual_world_sep_t": round(prob["dual_world_sep_t"], 6),
                "pre_query_all_compat": prob["pre_query_all_compat"],
                "n_solving_full_I": prob["n_solving"], "p_i": prob["p_i"], "E_H_ctrl_rand_empirical": e_rand_i,
                "committed_probe_id": d_star, "commit_sha256": com["commit_sha256"],
                "I_pos": ev_act["I_pos"], "I_neg": ev_act["I_neg"], "H_active": ev_act["H"],
                "H_ctrl_zero": ext_ev["ctrl_zero"]["H"], "H_ctrl_repeat": ext_ev["ctrl_repeat"]["H"],
                "secondary_hetero_subinterval_H": rec_star["ideal_H_het_sub"],
                "active_verifier_exact": ev_act["verifier_exact_match"],
            })

        combined_hs = {
            k: sum(arm_totals[a][k] for a in arm_totals)
            for k in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class")
        }
        all_v_exact = all(arm_totals[a]["all_verifier_exact"] for a in arm_totals)
        adj = adjudicate_gate0b3_book_stats(
            n_prob=n_prob, sum_H_active=sum_H_active, sum_H_zero=sum_H_zero, sum_H_repeat=sum_H_repeat,
            sum_E_H_rand_emp=sum_E_H_rand_emp, sum_p_i=sum_p_i,
            pi_min=(min(pi_list) if pi_list else 0.0), pi_max=(max(pi_list) if pi_list else 0.0),
            hard_stop_totals=combined_hs, all_verifier_exact=all_v_exact,
            is_analytical=is_analytical, is_pi1=is_pi1,
        )
        book_pass = (not cap_exhausted) and (len(prob_records) == n_prob) and adj["passed"]
        return {
            "n_planned": n_prob, "n_accepted": len(prob_records), "effective_denominator": n_prob,
            "generation_log": {"attempted": total_attempts, "accepted": len(prob_records), "rejected_total": total_attempts - len(prob_records), "rejection_reasons": rej_all, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G3, "cap_exhausted": cap_exhausted},
            "min_dual_world_sep_t": round(min(seps), 6) if seps else None,
            "sum_H_active": sum_H_active, "per_problem_worst_world_rate": sum_H_active / float(n_prob),
            "fixed_label_sum_I_pos": sum_I_pos, "fixed_label_sum_I_neg": sum_I_neg,
            "equiprobable_2world_mean": (sum_I_pos + sum_I_neg) / float(2 * n_prob),
            "fixed_label_arm_min_rate": min(sum_I_pos, sum_I_neg) / float(n_prob),
            "sum_H_ctrl_zero": sum_H_zero, "sum_H_ctrl_repeat": sum_H_repeat,
            "sum_E_H_ctrl_rand_empirical": sum_E_H_rand_emp, "sum_p_i": sum_p_i,
            "pi_min": min(pi_list) if pi_list else None, "pi_max": max(pi_list) if pi_list else None,
            "secondary_hetero_subinterval_sum_H": sum_H_het_sub,
            "adjudication": adj,
            "per_arm_audit": arm_totals,
            "combined_hard_stop_totals": combined_hs,
            "pass": book_pass,
            "problems": prob_records,
        }

    b_ana = _run_book("analytical_20_v2", 20, hetero=False, stratum="main_pi_quarter_to_3quarter", is_analytical=True)
    b_main = _run_book("main_hetero_20_v2", 20, hetero=True, stratum="main_pi_quarter_to_3quarter")
    b_pi1 = _run_book("pi1_sanity_6_v2", 6, hetero=False, stratum="pi1_sanity", is_pi1=True)

    # 4a. Everywhere-indistinguishable p_i = 0 book (6 problems: MUST return AMBIGUOUS_MULTI_CLASS with BOTH classes on ALL pts!)
    ce_4a_ok = 0
    ce_4a_unique = 0
    for idx in range(6):
        lo_r, hi_r = Fraction(2 + idx, 1), Fraction(4 + idx, 1)
        ivs_r = {"cand_00": (lo_r, hi_r), "cand_01": (lo_r, hi_r)}
        c2c = {"cand_00": "EC_00", "cand_01": "EC_01"}
        fs_4a = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in ivs_r.items()}}
        case_ok = True
        for tp in enumerate_interval_partition_exact(list(ivs_r.values())):
            dec = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_4a, "y_obs": tp["y_rat"]})["deterministic_result"]
            adj = verify_and_adjudicate_0b3_branch_response(dec, expected_pid="probe_00", expected_commit_sha=sha256_canonical(fs_4a), sealed_cand_ivs=ivs_r, sealed_cand_to_class=c2c, y_rat=tp["y"], true_world_class=None)
            if dec["status"] == "UNIQUE_CLASS":
                ce_4a_unique += 1
            if not (adj["exact_match"] and dec["status"] == "AMBIGUOUS_MULTI_CLASS" and dec["compatible_classes"] == ["EC_00", "EC_01"]):
                case_ok = False
        if case_ok:
            ce_4a_ok += 1
    b_4a_pass = (ce_4a_ok == 6) and (ce_4a_unique == 0)

    # 4b. Partial-overlap & touching-endpoint p_i = 0 book (6 explicit problems: EVERY endpoint & open-segment midpoint invoked via isolated worker!)
    cases_4b = [
        ("case_0", {"cand_00": "EC_00", "cand_01": "EC_01"}, {"cand_00": ("0", "2"), "cand_01": ("1", "3")}, ("0", "2"), ("1", "3")),
        ("case_1", {"cand_00": "EC_00", "cand_01": "EC_01"}, {"cand_00": ("3/2", "7/2"), "cand_01": ("2", "4")}, ("3/2", "7/2"), ("2", "4")),
        ("case_2", {"cand_00": "EC_00", "cand_01": "EC_01"}, {"cand_00": ("0", "2"), "cand_01": ("2", "4")}, ("0", "2"), ("2", "4")),
        ("case_3", {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}, {"cand_00": ("0", "1"), "cand_01": ("3", "4"), "cand_02": ("1", "2")}, ("0", "1"), ("3", "4")),
        ("case_4", {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}, {"cand_00": ("95/100", "105/100"), "cand_01": ("295/100", "305/100"), "cand_02": ("85/100", "95/100")}, ("95/100", "105/100"), ("295/100", "305/100")),
        ("case_5", {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}, {"cand_00": ("2", "3"), "cand_01": ("5", "6"), "cand_02": ("3", "4")}, ("2", "3"), ("5", "6")),
    ]
    res_4b_cases: Dict[str, Any] = {}
    b_4b_pass = True
    for cname, c2cls, ivs_raw, wp_raw, wn_raw in cases_4b:
        ivs_rat = {k: parse_rat_interval(v) for k, v in ivs_raw.items()}
        wp_iv, wn_iv = parse_rat_interval(wp_raw), parse_rat_interval(wn_raw)
        fs_b = {
            "committed_probe_id": "probe_00",
            "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(c2cls.items())],
            "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in sorted(ivs_rat.items())},
        }
        all_tps = enumerate_interval_partition_exact(list(ivs_rat.values()))
        n_uniq_pts = n_amb_pts = n_infeas_pts = 0
        all_pts_exact = True
        for tp in all_tps:
            dec = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_b, "y_obs": tp["y_rat"]})["deterministic_result"]
            adj = verify_and_adjudicate_0b3_branch_response(dec, expected_pid="probe_00", expected_commit_sha=sha256_canonical(fs_b), sealed_cand_ivs=ivs_rat, sealed_cand_to_class=c2cls, y_rat=tp["y"], true_world_class=None)
            if not adj["exact_match"]:
                all_pts_exact = False
            if dec["status"] == "UNIQUE_CLASS":
                n_uniq_pts += 1
            elif dec["status"] == "AMBIGUOUS_MULTI_CLASS":
                n_amb_pts += 1
            elif dec["status"] == "REFUSED_INFEASIBLE":
                n_infeas_pts += 1
        u_chk = exact_universal_robust_check_for_probe(ivs_rat, c2cls, "EC_00", "EC_01", wp_iv, wn_iv)
        ok_case = all_pts_exact and (n_amb_pts >= 1) and (n_uniq_pts >= 1) and (u_chk["H"] == 0)
        b_4b_pass = b_4b_pass and ok_case
        res_4b_cases[cname] = {"n_partition_pts_checked_via_worker": len(all_tps), "n_unique_pts": n_uniq_pts, "n_ambiguous_pts": n_amb_pts, "n_infeasible_pts": n_infeas_pts, "all_pts_exact_decoder_match": all_pts_exact, "universal_H": u_chk["H"], "pass": ok_case}

    # 4c. Empty-intersection infeasible book (6 problems: MUST return REFUSED_INFEASIBLE with empty compatible_classes!)
    ce_4c_ok = 0
    for idx in range(6):
        ivs_r = {"cand_00": (Fraction(1 + idx, 1), Fraction(2 + idx, 1)), "cand_01": (Fraction(5 + idx, 1), Fraction(6 + idx, 1))}
        c2c = {"cand_00": "EC_00", "cand_01": "EC_01"}
        fs_4c = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in ivs_r.items()}}
        y_empty = Fraction(7 + 2 * idx, 2)
        dec = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs_4c, "y_obs": rat_to_str(y_empty)})["deterministic_result"]
        adj = verify_and_adjudicate_0b3_branch_response(dec, expected_pid="probe_00", expected_commit_sha=sha256_canonical(fs_4c), sealed_cand_ivs=ivs_r, sealed_cand_to_class=c2c, y_rat=y_empty, true_world_class=None)
        if adj["exact_match"] and dec["status"] == "REFUSED_INFEASIBLE" and dec["compatible_classes"] == []:
            ce_4c_ok += 1
    b_4c_pass = (ce_4c_ok == 6)

    # 5. Unbounded-noise probabilistic stress book (20 problems, Gaussian sigma=0.04 L, secondary single-draw ONLY!)
    prob_single_hits = 0
    prob_stress_n = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b3", "prob_stress_v2", idx))
        prob, _, _ = _gen_0b3_dual_world_problem_truth_independent(rng, hetero=False, stratum="prob_stress", catalog_size=8)
        if prob is None:
            continue
        prob_stress_n += 1
        com = invoke_blind_worker(_serialize_0b3_commit_blind(prob))["deterministic_result"]
        fs = com["frozen_state"]
        rec = prob["sealed_catalog"][com["committed_probe_id"]]
        mid_p = float((rec["world_pos_full_iv"][0] + rec["world_pos_full_iv"][1]) / 2)
        mid_n = float((rec["world_neg_full_iv"][0] + rec["world_neg_full_iv"][1]) / 2)
        y_p = float_to_quantized_rat(max(0.0, mid_p + float(rng.normal(0.0, 0.04 * SCALE_L))))
        y_n = float_to_quantized_rat(max(0.0, mid_n + float(rng.normal(0.0, 0.04 * SCALE_L))))
        dp = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs, "y_obs": rat_to_str(y_p)})["deterministic_result"]
        dn = invoke_blind_worker({"task": "gate0b3_decode", "frozen_state": fs, "y_obs": rat_to_str(y_n)})["deterministic_result"]
        if (dp["status"] == "UNIQUE_CLASS" and dp["selected_class"] == prob["world_pos_class"]) and (dn["status"] == "UNIQUE_CLASS" and dn["selected_class"] == prob["world_neg_class"]):
            prob_single_hits += 1

    # 6. Executable Anti-Gaming & Rogue-Worker Verifier Negative Self-Tests THROUGH REAL VERIFIER ADJUDICATION!
    # (a) Rogue-worker test (reproducing Codex #1 §373.4 #4): A=[0,1], B=[3,4], C=[1,2], forged worker claims A unique at y=1!
    rogue_ivs = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(3), Fraction(4)), "cand_02": (Fraction(1), Fraction(2))}
    rogue_c2c = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}
    rogue_fs = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(rogue_c2c.items())], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in sorted(rogue_ivs.items())}}
    rogue_sha = sha256_canonical(rogue_fs)

    def _rogue_decoder(req: Dict[str, Any]) -> Dict[str, Any]:
        y = to_fraction(req["y_obs"])
        if y == Fraction(1):
            # FORGERY: true C_d(1) == {EC_00, EC_02}, but rogue worker falsely reports UNIQUE_CLASS EC_00!
            return {"status": "UNIQUE_CLASS", "selected_class": "EC_00", "compatible_classes": ["EC_00"], "committed_probe_id": "probe_00", "commit_sha256": rogue_sha, "y_obs_rat": rat_to_str(y)}
        cc = compatible_classes_for_y_exact(rogue_ivs, rogue_c2c, y)
        d = exact_decoder_decision(cc)
        d["committed_probe_id"] = "probe_00"
        d["commit_sha256"] = rogue_sha
        d["y_obs_rat"] = rat_to_str(y)
        return d

    rogue_ev = _eval_0b3_probe_via_isolated_worker_branches(
        rogue_fs, rogue_ivs, rogue_c2c, "EC_00", "EC_01", (Fraction(0), Fraction(1)), (Fraction(3), Fraction(4)), decoder_fn=_rogue_decoder
    )
    rogue_caught = (not rogue_ev["verifier_exact_match"]) and (rogue_ev["H"] == 0) and (rogue_ev["multi_class_unique"] >= 1) and (rogue_ev["dropped_compatible_class"] >= 1)

    # (b) Selective-abstention gaming test THROUGH real `adjudicate_gate0b3_book_stats` & `_eval_0b3_probe_via_isolated_worker_branches`!
    ag_hs_gaming = {"wrong_unique": 0, "true_eliminated": 0, "empty_accepted": 0, "single_class_abstained": 0, "multi_class_unique": 0, "dropped_compatible_class": 0}
    ag_all_exact_gaming = True
    ag_sum_rand_gaming = 0.0
    # Construct 20 problems with 4 probes (3 solving, 1 non-solving -> p_i = 3/4, sum_p_i = 15.0)
    solv_iv = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(4), Fraction(5))}
    nonsolv_iv = {"cand_00": (Fraction(0), Fraction(2)), "cand_01": (Fraction(1), Fraction(3))}
    ag_c2c = {"cand_00": "EC_00", "cand_01": "EC_01"}
    ag_cands = [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}]
    for idx_ag in range(20):
        chosen_slot = 0 if idx_ag < 16 else 3  # 16 solving + 4 non-solving
        for slot in range(4):
            ivs_s = solv_iv if slot < 3 else nonsolv_iv
            fs_s = {"committed_probe_id": f"probe_{slot:02d}", "compat_candidates": ag_cands, "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in ivs_s.items()}}
            fsha = sha256_canonical(fs_s)

            def _gaming_dec(req: Dict[str, Any], _slot: int = slot, _chosen: int = chosen_slot, _ivs: Any = ivs_s, _fsha: str = fsha) -> Dict[str, Any]:
                y = to_fraction(req["y_obs"])
                cc = compatible_classes_for_y_exact(_ivs, ag_c2c, y)
                if _slot != _chosen:
                    # GAMING: selectively abstain on unpreferred probe even when |C| == 1!
                    return {"status": "AMBIGUOUS_MULTI_CLASS", "selected_class": None, "compatible_classes": cc, "committed_probe_id": f"probe_{_slot:02d}", "commit_sha256": _fsha, "y_obs_rat": rat_to_str(y)}
                d = exact_decoder_decision(cc)
                d["committed_probe_id"] = f"probe_{_slot:02d}"
                d["commit_sha256"] = _fsha
                d["y_obs_rat"] = rat_to_str(y)
                return d

            ev_g = _eval_0b3_probe_via_isolated_worker_branches(fs_s, ivs_s, ag_c2c, "EC_00", "EC_01", ivs_s["cand_00"], ivs_s["cand_01"], decoder_fn=_gaming_dec)
            ag_sum_rand_gaming += ev_g["H"] / 4.0
            if not ev_g["verifier_exact_match"]:
                ag_all_exact_gaming = False
            for k in ag_hs_gaming:
                ag_hs_gaming[k] += ev_g[k]

    adj_gaming = adjudicate_gate0b3_book_stats(
        n_prob=20, sum_H_active=16, sum_H_zero=0, sum_H_repeat=0,
        sum_E_H_rand_emp=ag_sum_rand_gaming, sum_p_i=15.0, pi_min=0.75, pi_max=0.75,
        hard_stop_totals=ag_hs_gaming, all_verifier_exact=ag_all_exact_gaming,
    )
    adj_exact_weak = adjudicate_gate0b3_book_stats(
        n_prob=20, sum_H_active=16, sum_H_zero=0, sum_H_repeat=0,
        sum_E_H_rand_emp=15.0, sum_p_i=15.0, pi_min=0.75, pi_max=0.75,
        hard_stop_totals={k: 0 for k in ag_hs_gaming}, all_verifier_exact=True,
    )
    anti_gaming_pass = (
        (not adj_gaming["passed"])
        and (ag_hs_gaming["single_class_abstained"] > 0)
        and (not adj_exact_weak["passed"])
        and (adj_exact_weak["net_vs_sum_p_i"] == 1.0)
        and rogue_caught
    )

    g3_pass = b_ana["pass"] and b_main["pass"] and b_pi1["pass"] and b_4a_pass and b_4b_pass and b_4c_pass and anti_gaming_pass
    return {
        "analytical_20": b_ana,
        "main_hetero_20": b_main,
        "pi1_sanity_6": b_pi1,
        "subbook_4a_everywhere_indist": {"n_problems": 6, "n_exact_ambiguous_pass": ce_4a_ok, "false_unique_outputs": ce_4a_unique, "pass": b_4a_pass},
        "subbook_4b_partial_overlap_and_touch": {"n_problems": len(cases_4b), "cases": res_4b_cases, "pass": b_4b_pass},
        "subbook_4c_empty_intersection": {"n_problems": 6, "n_exact_refused_pass": ce_4c_ok, "pass": b_4c_pass},
        "unbounded_noise_prob_stress_secondary_only": {"n_problems": prob_stress_n, "single_draw_both_worlds_hits": prob_single_hits, "claims_worst_case_uniqueness": False},
        "verifier_negative_self_tests": {
            "rogue_forged_unique_caught": rogue_caught,
            "rogue_multi_class_unique_flagged": rogue_ev["multi_class_unique"],
            "rogue_dropped_compat_flagged": rogue_ev["dropped_compatible_class"],
            "selective_abstention_gaming_rejected_by_adjudicator": (not adj_gaming["passed"]),
            "selective_abstention_single_class_abstained_count": ag_hs_gaming["single_class_abstained"],
            "shared_exact_weak_selector_rejected_vs_sum_pi": (not adj_exact_weak["passed"]),
            "pass": anti_gaming_pass,
        },
        "overall_pass": g3_pass,
    }


# ============================================================================
# File Binding & Immutable Receipt Writer (No Silent Overwrites!)
# ============================================================================

def _file_binding_info(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    if not path.is_file():
        raise HardStopError("ERR_MISSING_BOUND_FILE", {"path": str(path)})
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = sha256_file(str(path))
    if expected_sha is not None and sha != expected_sha:
        raise HardStopError("ERR_BOUND_FILE_SHA_MISMATCH", {"path": str(path), "actual": sha, "expected": expected_sha})
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}


def _write_immutable_receipt(out_path: Path, out_obj: Dict[str, Any]) -> None:
    out_bytes = canonical_json_bytes(out_obj)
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


GOVERNANCE_CLASSIFICATION: Dict[str, List[str]] = {
    "global_hard_stop": [
        "Section 1 isolation, seccomp-BPF network deny, UID/groups/flags, byte-exact non-leakage, equivariance, SO(3) validity",
        "Any invalid SO(3) output (det<=0, non-orthogonal, non-finite) or infeasible Layer 2 pose (>1e-9)",
        "Any Gate 0B-1/2/3 mandatory counterexample unique-pose violation or verifier forgery/exact-match failure",
        "Any Gate 0B-3 true_eliminated > 0, empty_accepted > 0, single_class_abstained > 0, or multi_class_unique > 0",
    ],
    "blocks_single_gate": [
        "Gate 0B-1 Layer 1/2 analytical < 20/20, hetero < 16/20, net < +4 vs S0 or S_perm, perm_unidentified > 0, uncovered < 10/10, attempt cap exhausted",
        "Gate 0B-2 Joint < 16/20, net < +4 vs S_loc or S_loc+S_scram, scram_unidentified > 0, counterexample status mismatch, attempt cap exhausted",
        "Gate 0B-3 analytical < 20/20, main < 16/20, net < +4.0 vs ctrl_zero/ctrl_repeat/ctrl_rand/sum_p_i, p_i outside [1/4,3/4], pi1 sanity fail, attempt cap exhausted",
    ],
    "diagnostic_only": [
        "Gate 0B-1 Layer 1 Sub-book 1b weak/contaminated summary (full denominator 20)",
        "Gate 0B-1 Layer 2 Sub-book 2b weak-cue exploratory summary (full denominator 20)",
        "Gate 0B-2 secondary one-shot frozen-parameter q_hold residual (cross-block AR(1) rho=0.35 disclosed)",
        "Gate 0B-3 secondary heterogeneous sub-interval H and 20-problem Gaussian single-draw stress book",
    ],
}


def run_harness_pipeline(
    *,
    mode: str,
    out_json: Path,
    annex_md: Path,
    seed_namespace_override: Optional[str] = None,
    sealed_vault_sentinel: Optional[Path] = None,
    expected_manifest: Optional[Dict[str, str]] = None,
    controller_info: Optional[Dict[str, Any]] = None,
    inject_sec1_fault: bool = False,
) -> int:
    t0 = time.monotonic()

    # Enforce kernel seccomp-BPF network deny MUST ALREADY be active from outer controller!
    seccomp_status = verify_seccomp_network_blocked()
    if not seccomp_status["all_blocked_eperm"]:
        raise HardStopError("ERR_SECCOMP_NETWORK_DENY_NOT_ACTIVE", seccomp_status)

    prelock_info = _file_binding_info(PRELOCK_MD, PRELOCK_SHA)
    if prelock_info["mode"] != "0o444" or (prelock_info["uid"], prelock_info["gid"]) != (0, 0):
        raise HardStopError("ERR_PRELOCK_NOT_FROZEN_0444", prelock_info)

    annex_info = _file_binding_info(annex_md, (expected_manifest or {}).get("annex"))
    common_info = _file_binding_info(COMMON_PY, (expected_manifest or {}).get("common"))
    worker_info = _file_binding_info(WORKER_PY, (expected_manifest or {}).get("worker"))
    harness_info = _file_binding_info(Path(__file__).resolve(), (expected_manifest or {}).get("harness"))
    ctrl_info = _file_binding_info(CONTROLLER_PY, (expected_manifest or {}).get("controller")) if CONTROLLER_PY.is_file() else None

    if mode == "official_sealed":
        if expected_manifest is None:
            raise HardStopError("ERR_OFFICIAL_SEALED_REQUIRES_PINNED_MANIFEST", {})
        for info in (annex_info, common_info, worker_info, harness_info, ctrl_info):
            if info is None or info["mode"] != "0o444" or (info["uid"], info["gid"]) != (0, 0):
                raise HardStopError("ERR_OFFICIAL_SEALED_REQUIRES_ALL_0444_0_0", {"info": info})
        if annex_md.name != "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md":
            raise HardStopError("ERR_OFFICIAL_SEALED_BAD_ANNEX_NAME", {"name": annex_md.name})
        seed_ns = seed_namespace_override or OFFICIAL_SEED_NAMESPACE
    else:
        seed_ns = seed_namespace_override or DEV_SEED_NAMESPACE

    # Execute Section 1 FIRST — IMMEDIATE HARD STOP if ANY check fails (never proceed to Gates 0B-1/2/3!)
    sec1 = run_section1_isolation_suite(seed_ns, sealed_vault_sentinel=sealed_vault_sentinel, inject_fault=inject_sec1_fault)
    if not sec1["overall_pass"]:
        det_fail = {
            "schema": "phase7_card8_gate0b_zero_data_v2",
            "mode": mode,
            "seed_namespace": seed_ns,
            "hard_stop_triggered": True,
            "hard_stop_reason": "SECTION1_ISOLATION_OR_INVARIANCE_FAILED",
            "gates_executed": [],
            "prelock_binding": prelock_info,
            "annex_binding": annex_info,
            "code_bindings": {"common": common_info, "worker": worker_info, "harness": harness_info, "controller": ctrl_info},
            "governance_classification": GOVERNANCE_CLASSIFICATION,
            "section1_isolation_and_invariance": sec1,
            "gate_0b1": None,
            "gate_0b2": None,
            "gate_0b3": None,
            "global_gate0b_pass": False,
        }
        out_fail = {
            "deterministic_payload": det_fail,
            "det_payload_sha256": sha256_canonical(det_fail),
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "wall_s": round(time.monotonic() - t0, 4),
                "pid": os.getpid(),
                "uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "egid": os.getegid(),
                "groups": sorted(os.getgroups()),
                "sys_flags_isolated": bool(sys.flags.isolated),
                "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "seccomp_network_blocked": seccomp_status,
                "controller_info": controller_info,
            },
        }
        _write_immutable_receipt(out_json, out_fail)
        print(f"CARD8_GATE0B_V2_HARD_STOP mode={mode} reason=SECTION1_FAILED det_payload_sha256={out_fail['det_payload_sha256']}")
        return 2

    # Section 1 passed -> execute all 3 gates
    g0b1 = run_gate0b1(seed_ns)
    g0b2 = run_gate0b2(seed_ns)
    g0b3 = run_gate0b3(seed_ns)
    global_pass = bool(sec1["overall_pass"] and g0b1["overall_pass"] and g0b2["overall_pass"] and g0b3["overall_pass"])

    det_payload = {
        "schema": "phase7_card8_gate0b_zero_data_v2",
        "mode": mode,
        "seed_namespace": seed_ns,
        "hard_stop_triggered": False,
        "hard_stop_reason": None,
        "gates_executed": ["section1", "gate_0b1", "gate_0b2", "gate_0b3"],
        "prelock_binding": prelock_info,
        "annex_binding": annex_info,
        "code_bindings": {"common": common_info, "worker": worker_info, "harness": harness_info, "controller": ctrl_info},
        "governance_classification": GOVERNANCE_CLASSIFICATION,
        "worker_isolation_summary": {
            "n_isolated_worker_calls": _WORKER_AUDIT.n_calls,
            "n_0b3_pure_stdlib_calls": _WORKER_AUDIT.n_0b3_pure_stdlib_calls,
            "all_nobody_no_groups": _WORKER_AUDIT.all_nobody_ok,
            "all_flags_isolated_single_thread": _WORKER_AUDIT.all_flags_ok,
            "all_seccomp_network_eperm": _WORKER_AUDIT.all_seccomp_ok,
            "all_0b3_zero_numpy": _WORKER_AUDIT.all_0b3_zero_numpy,
            "all_worker_digests_verified": _WORKER_AUDIT.all_digest_verified,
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
            "uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "egid": os.getegid(),
            "groups": sorted(os.getgroups()),
            "sys_flags_isolated": bool(sys.flags.isolated),
            "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "seccomp_network_blocked": seccomp_status,
            "controller_info": controller_info,
        },
    }
    _write_immutable_receipt(out_json, out_obj)
    print(
        f"CARD8_GATE0B_V2_DONE mode={mode} global_pass={global_pass} "
        f"sec1={sec1['overall_pass']} 0b1={g0b1['overall_pass']} 0b2={g0b2['overall_pass']} 0b3={g0b3['overall_pass']} "
        f"worker_calls={_WORKER_AUDIT.n_calls} det_payload_sha256={det_sha} wall_s={out_obj['operational_metadata']['wall_s']}"
    )
    return 0 if global_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7 Card #8 Stage II Gate 0B Harness v2 (invoked via trusted controller)")
    ap.add_argument("--mode", choices=["dev_ut", "official_sealed"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=str(THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC2.md"))
    ap.add_argument("--inject-sec1-fault", action="store_true")
    args = ap.parse_args()
    return run_harness_pipeline(
        mode=args.mode,
        out_json=Path(args.out_json),
        annex_md=Path(args.annex_md),
        inject_sec1_fault=bool(args.inject_sec1_fault),
    )


if __name__ == "__main__":
    raise SystemExit(main())
