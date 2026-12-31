#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Sealed Generator, Independent Verifier, and Isolated
Subprocess Orchestrator for Zero-Data Gate 0B-1 / 0B-2 / 0B-3 (`card8_gate0b_harness_v7.py`).

STRICT GOVERNANCE (Closing 100% of Codex #1 §383.2):
  1. Strict exact-integer & algebraic-identity budget/counter verification (`_is_exact_int`,
     `_is_nonneg_int`: rejects bools, floats such as 48.5, strings, negatives, and None!) BEFORE
     any early return across ALL L1 (incl. S0 max_candidates_ceiling & n_compatible_candidates),
     ALL L2 paths (all 7 budget fields + n_clusters, exact sum identity & bounds, zero int()
     truncation in summaries), ALL 0B-2 fields, AND ALL live 0B-3 commit/decode budget fields.
  2. Gate 0B-3 independent optimal-selection & commitment verification + strict immediate
     branch-level HardStopError across ALL books INCLUDING `prob_stress` (pos verified before neg).
  3. Complete mid-run HardStopError partial-prefix preservation registering EVERY completed
     sub-book (including L1, G2 gen_log, and G3 ana/main/pi1/4a/4b/4c + prob_stress gen_log prefix)
     in immutable 0o444 failure receipts, plus symmetric `n_unique_wrong` on both L1_1b & L2_2b.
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

from card8_gate0b_common_v7 import (  # noqa: E402
    B_MEAS_HETERO_0B3_RAT,
    B_WORK_0B3_RAT,
    DECOY_GEN_MAX_ATTEMPTS,
    DELTA_FWD_0B3_RAT,
    DUAL_SEP_DEG,
    DUAL_SEP_T,
    EPS_DET,
    EPS_ORTHO,
    FEAS_EPS,
    G2_DRAW_T_BOX,
    L1_1B_CONTAM_MAX,
    L1_1B_CONTAM_MIN,
    L1_DRAW_T_BOX,
    L1_HETERO_EXACT_TOL,
    L1_HETERO_MARKER_NOISE,
    L1_HETERO_MEAS_NOISE,
    L1_HETERO_PATCH_SLACK,
    L1_HETERO_UPPER_SLACK,
    L2_2A_DRAW_T_BOX,
    L2_2B_CONTAM_PATCH_MAX,
    L2_2B_CONTAM_PATCH_MIN,
    L2_2B_CONTAM_UPPER_MAX,
    L2_2B_CONTAM_UPPER_MIN,
    L2_2B_MARKER_NOISE,
    L2_2B_PATCH_SLACK,
    L2_2B_UPPER_SLACK,
    L2_GRID_N_ROT,
    L2_LM_STAGE1_ITERS,
    L2_LM_STAGE2_POLISH_ITERS,
    L2_MAIN_DRAW_T_BOX,
    L2_MAIN_EXACT_TOL,
    L2_MAIN_MARKER_NOISE,
    L2_MAIN_MEAS_NOISE,
    L2_SIMPLEX_MIN_S2,
    L2_SIMPLEX_MIN_SM,
    LIB_GEN_MAX_ATTEMPTS,
    OMEGA_L2_RADIUS,
    PHANTOM_GEN_MAX_ATTEMPTS,
    POS_TOL_DEG,
    POS_TOL_T,
    Q_FULL,
    Q_HOLD,
    Q_WORK,
    Q_WORK_N,
    SCALE_L,
    SCAT_ALPHA_MAX,
    SCAT_ALPHA_MIN,
    SCAT_BETA0_FRAC_MAX,
    SCAT_BETA1_FRAC_MAX,
    SCAT_REL_NOISE,
    SCAT_RHO_AR1,
    SCRAM_COV_RATIO_MAX,
    SCRAM_COV_RATIO_MIN,
    SCRAM_SMOOTH_RATIO_MAX,
    SCRAM_SMOOTH_RATIO_MIN,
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
    canonical_pca_frame,
    canonical_restraint_signature,
    check_analytical_restraint_contradiction,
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
    in_omega_ball,
    invert_common_rigid,
    load_json_strict_no_dup,
    parse_rat_interval,
    point_in_closed_interval_exact,
    poses_disjoint_under_symmetry,
    project_into_omega_ball,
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
WORKER_PY = THIS_DIR / "card8_gate0b_worker_v7.py"
COMMON_PY = THIS_DIR / "card8_gate0b_common_v7.py"
CONTROLLER_PY = THIS_DIR / "run_card8_gate0b_controller_v7.py"

DEV_SEED_NAMESPACE = "CARD8_GATE0B_DEV_UT_NAMESPACE_V7_0"
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"

MAX_ATTEMPTS_PER_PROBLEM_L1: int = 2000
MAX_ATTEMPTS_PER_PROBLEM_L2: int = 2000
MAX_ATTEMPTS_PER_PROBLEM_G2: int = 2000
MAX_ATTEMPTS_PER_PROBLEM_G3: int = 4000


class HardStopError(RuntimeError):
    """Structured immediate global hard-stop exception (never stripped by -O)."""

    def __init__(self, code: str, detail: Dict[str, Any]):
        super().__init__(f"HARD_STOP:{code}")
        self.code = code
        self.detail = detail


class WorkerAuditTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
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

    priv_root = Path(tempfile.mkdtemp(prefix="c8_g0b3_wrk_"))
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

        if pkt.get("task") in ("gate0b3_commit", "gate0b3_decode"):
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


def _run_shuffled_isolated_tasks_with_immediate_verify(
    rng: np.random.Generator,
    task_map: Dict[str, Dict[str, Any]],
    verify_hooks: Optional[Dict[str, Callable[[Dict[str, Any]], None]]] = None,
    _worker_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Invoke each task in a fresh isolated nobody subprocess in pre-locked shuffled order,
    AND run its independent verifier hook IMMEDIATELY upon return so any hard-stop violation
    halts BEFORE calling the next worker!
    """
    call_fn = _worker_fn or invoke_blind_worker
    keys = sorted(task_map.keys())
    perm = rng.permutation(len(keys))
    out: Dict[str, Dict[str, Any]] = {}
    for p_idx in perm:
        k = keys[int(p_idx)]
        res = call_fn(task_map[k])
        if verify_hooks and k in verify_hooks:
            verify_hooks[k](res["deterministic_result"])
        out[k] = res
    return out


# ============================================================================
# Strict Blind Packet Serializers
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
        "domain_radius": float(rec.get("domain_radius", OMEGA_L2_RADIUS)),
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
# Shared Phantom, Uniform Library-First, C4 Orbit, & Independent Verifiers
# ============================================================================

def gen_nondegenerate_phantom(rng: np.random.Generator, n_p: int = 12, n_r: int = 10, L: float = SCALE_L) -> Tuple[np.ndarray, np.ndarray]:
    def _sample(n: int, box: float, min_sep: float, min_sv: float) -> np.ndarray:
        for _ in range(PHANTOM_GEN_MAX_ATTEMPTS):
            pts = rng.uniform(-box, box, size=(n, 3))
            pts -= np.mean(pts, axis=0, keepdims=True)
            diffs = pts[:, None, :] - pts[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1) + np.eye(n) * 1e9
            if float(np.min(dists)) < min_sep:
                continue
            _, s, _ = np.linalg.svd(pts, full_matrices=False)
            if len(s) == 3 and float(s[2]) >= min_sv:
                if (float(s[0]) - float(s[1])) > 0.02 * L and (float(s[1]) - float(s[2])) > 0.02 * L:
                    return pts
        raise RuntimeError("ERR_PHANTOM_GEN_FAILED")

    return _sample(n_p, 0.8 * L, 0.15 * L, 0.25 * L), _sample(n_r, 0.6 * L, 0.15 * L, 0.20 * L)


def gen_uniform_candidate_library_first(
    rng: np.random.Generator,
    M: int,
    *,
    L: float = SCALE_L,
    t_box: float = L1_DRAW_T_BOX,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], int, np.ndarray, np.ndarray, str]:
    raw: List[Tuple[np.ndarray, np.ndarray]] = []
    attempts = 0
    while len(raw) < M:
        attempts += 1
        if attempts > LIB_GEN_MAX_ATTEMPTS:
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
    prio_perm = rng.permutation(M)
    blind_cands: List[Dict[str, Any]] = []
    for new_i, old_i in enumerate(perm):
        Rc, tc = raw[int(old_i)]
        blind_cands.append({
            "cid": f"cand_{new_i:02d}",
            "equiv_class": f"EC_{int(cls_perm[int(old_i)]):03d}",
            "priority_rank": int(prio_perm[int(old_i)]),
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
    raw: List[Tuple[np.ndarray, np.ndarray, str]] = [
        (project_so3(Rf), np.asarray(tf, dtype=np.float64), str(clsf)) for Rf, tf, clsf in forced_entries
    ]
    next_cls_idx = len(raw) + 1
    attempts = 0
    while len(raw) < M:
        attempts += 1
        if attempts > LIB_GEN_MAX_ATTEMPTS:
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
    prio_perm = rng.permutation(len(raw))

    blind_cands: List[Dict[str, Any]] = []
    for new_i, old_i in enumerate(perm):
        Rc, tc, old_cls = raw[int(old_i)]
        blind_cands.append({
            "cid": f"cand_{new_i:02d}",
            "equiv_class": cls_map[old_cls],
            "priority_rank": int(prio_perm[int(old_i)]),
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
    if not restraints:
        return {"legal": False, "decoy": None, "six_props_matched": False, "orig_sig": None, "decoy_sig": None}
    orig_sig = canonical_restraint_signature(restraints)
    orig_props = restraint_matched_six_properties(restraints)
    for _ in range(DECOY_GEN_MAX_ATTEMPTS):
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
        order = rng.permutation(len(cand))
        cand_shuf = [cand[int(o)] for o in order]
        decoy_sig = canonical_restraint_signature(cand_shuf)
        if decoy_sig != orig_sig:
            decoy_props = restraint_matched_six_properties(cand_shuf)
            if decoy_props != orig_props:
                raise HardStopError("ERR_DECOY_SIX_PROPS_MISMATCH", {"orig": orig_props, "decoy": decoy_props})
            return {"legal": True, "decoy": cand_shuf, "six_props_matched": True, "orig_sig": orig_sig, "decoy_sig": decoy_sig}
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
        "n_total": len(hits_a), "wins": wins, "losses": losses, "ties": ties, "uncomparable": uncomp,
        "net": (wins - losses) if uncomp == 0 else None,
        "net_undefined_reason": ("UNCOMPARABLE_ITEMS_PRESENT" if uncomp > 0 else None),
    }


def _is_nonneg_int(val: Any) -> bool:
    """Reject bools (True/False), floats (e.g. 48.5), strings, None, and negative integers (closing Codex #1 §383.2)."""
    return isinstance(val, int) and (not isinstance(val, bool)) and val >= 0


def _is_exact_int(val: Any, expected: int) -> bool:
    """Reject float truncation (e.g. 4.5), bools (True==1), strings, and None (closing Codex #1 §381.2 #2 & §383.2)."""
    return isinstance(val, int) and (not isinstance(val, bool)) and val == expected


def _verifier_cand_prio(c: Dict[str, Any]) -> int:
    if "priority_rank" in c:
        return int(c["priority_rank"])
    return int(str(c["cid"]).split("_")[-1]) if "_" in str(c["cid"]) else 0


def verify_full_0b1_output(
    res: Dict[str, Any],
    *,
    layer: int,
    P: np.ndarray,
    R_local: np.ndarray,
    restraints: Optional[List[Dict[str, Any]]],
    candidates: Optional[List[Dict[str, Any]]] = None,
    sym_ops: Optional[List[Dict[str, Any]]] = None,
    omega_radius: float = OMEGA_L2_RADIUS,
    forbid_unique_hard_stop: bool = False,
    context_tag: str = "",
) -> Dict[str, Any]:
    """
    FULL INDEPENDENT OUTPUT, SELECTION, & COVERAGE CONSISTENCY VERIFICATION (closing Codex #1 §377.2 #1!):
      - Validates SO(3), SE(3)-equivariant ball Omega, restraint feasibility <= FEAS_EPS (1e-9),
        AND immediate hard stop on forbidden false-unique counterexamples.
      - Layer 1: independently recomputes S0 geometric anchor (restraints is None) OR exact compatible
        classes & canonical winner (restraints non-None) from arm-visible inputs and enforces exact match!
      - Layer 2:
          * S0 (restraints is None): independently recomputes canonical PCA geometric anchor (R0, t0),
            requires UNIQUE_POSE, len(proposed_modes)==1, top-level == proposed_modes[0] == (R0, t0)!
          * Empty restraints ([]): requires AMBIGUOUS_MULTI_CLASS, proposed_modes==[], n_clusters==0,
            ambiguity_reason == "EMPTY_RESTRAINTS_CONTINUOUS_MANIFOLD"!
          * Non-empty restraints: checks every mode in proposed_modes, checks exact pairwise disjointness
            under declared physical sym_ops vs status (UNIQUE_POSE requires non-empty modes, top-level ==
            proposed_modes[0], AND ZERO disjoint pairs; AMBIGUOUS_MULTI_CLASS requires >=2 modes with at
            least one disjoint pair; REFUSED_INFEASIBLE requires 0 modes), guaranteeing hit <= covered!
    """
    status = str(res.get("status"))
    if status not in ("UNIQUE_POSE", "AMBIGUOUS_MULTI_CLASS", "REFUSED_INFEASIBLE"):
        raise HardStopError("ERR_0B1_UNKNOWN_STATUS", {"tag": context_tag, "status": status})

    if forbid_unique_hard_stop and status == "UNIQUE_POSE":
        raise HardStopError("ERR_0B1_COUNTEREXAMPLE_FALSE_UNIQUE", {"tag": context_tag, "res_status": status})

    p_cent = np.mean(P, axis=0)
    r_cent = np.mean(R_local, axis=0)
    eff_sym = sym_ops if sym_ops else [{"name": "identity"}]

    # Check top-level pose validity & presence
    Rm_top: Optional[np.ndarray] = None
    tm_top: Optional[np.ndarray] = None
    if status == "UNIQUE_POSE":
        if res.get("R") is None or res.get("t") is None:
            raise HardStopError("ERR_0B1_UNIQUE_MISSING_POSE", {"tag": context_tag})
        Rm_top = np.asarray(res["R"], dtype=np.float64)
        tm_top = np.asarray(res["t"], dtype=np.float64)
        v = validate_so3(Rm_top, EPS_ORTHO, EPS_DET)
        if not v["ok"]:
            raise HardStopError("ERR_0B1_TOP_INVALID_SO3", {"tag": context_tag, "v": v})
        if layer == 2 and not in_omega_ball(tm_top, p_cent, omega_radius):
            raise HardStopError("ERR_0B1_L2_TOP_OUTSIDE_OMEGA", {"tag": context_tag, "dist": float(np.linalg.norm(tm_top - p_cent)), "radius": omega_radius})
        if restraints is not None:
            mv = max((restraint_violation(r, P, R_local, Rm_top, tm_top) for r in restraints), default=0.0)
            if mv > FEAS_EPS:
                raise HardStopError("ERR_0B1_TOP_POSE_INFEASIBLE", {"tag": context_tag, "max_viol": mv, "feas_eps": FEAS_EPS})
    else:
        if res.get("R") is not None or res.get("t") is not None:
            raise HardStopError("ERR_0B1_NONUNIQUE_HAS_TOP_POSE", {"tag": context_tag, "status": status})
        if layer == 1 and (res.get("selected_cid") is not None or res.get("selected_class") is not None):
            raise HardStopError("ERR_0B1_L1_NONUNIQUE_HAS_SELECTION", {"tag": context_tag, "status": status, "selected_cid": res.get("selected_cid"), "selected_class": res.get("selected_class")})

    # ---------------- LAYER 1 INDEPENDENT FULL RECOMPUTATION ----------------
    if layer == 1:
        cands = list(candidates or [])
        bud = res.get("budget")
        if not isinstance(bud, dict):
            raise HardStopError("ERR_0B1_L1_MISSING_BUDGET", {"tag": context_tag})
        if not _is_exact_int(bud.get("max_candidates_ceiling"), len(cands)):
            raise HardStopError("ERR_0B1_L1_BUDGET_CEILING_MISMATCH", {"tag": context_tag, "ret": bud.get("max_candidates_ceiling"), "exp": len(cands)})
        if not _is_exact_int(bud.get("n_candidates_evaluated"), len(cands)):
            raise HardStopError("ERR_0B1_L1_BUDGET_CAND_COUNT_MISMATCH", {"tag": context_tag, "ret": bud.get("n_candidates_evaluated"), "exp": len(cands)})
        exp_n_rests_eval = 0 if restraints is None else len(cands) * len(restraints)
        if not _is_exact_int(bud.get("n_restraints_evaluated"), exp_n_rests_eval):
            raise HardStopError("ERR_0B1_L1_BUDGET_RESTR_EVAL_MISMATCH", {"tag": context_tag, "ret": bud.get("n_restraints_evaluated"), "exp": exp_n_rests_eval})

        if restraints is None:
            if not _is_exact_int(bud.get("n_compatible_candidates"), len(cands)):
                raise HardStopError("ERR_0B1_L1_S0_BUDGET_COMPAT_MISMATCH", {"tag": context_tag, "ret": bud.get("n_compatible_candidates"), "exp": len(cands)})
            if bud.get("unused_restraint_evals_reason") != "NO_OBSERVATIONS_S0_ANCHOR":
                raise HardStopError("ERR_0B1_L1_S0_UNUSED_REASON_MISMATCH", {"tag": context_tag, "ret": bud.get("unused_restraint_evals_reason")})
            scored_s0 = []
            for c in cands:
                Rc = np.asarray(c["R"], dtype=np.float64)
                tc = np.asarray(c["t"], dtype=np.float64)
                d_com = float(np.linalg.norm((tc + Rc @ r_cent) - p_cent))
                scored_s0.append((round(d_com, 10), _verifier_cand_prio(c), c))
            scored_s0.sort(key=lambda x: (x[0], x[1]))
            exp_c = scored_s0[0][2]
            exp_cid, exp_cls = str(exp_c["cid"]), str(exp_c["equiv_class"])
            if status != "UNIQUE_POSE" or str(res.get("selected_cid")) != exp_cid or str(res.get("selected_class")) != exp_cls:
                raise HardStopError("ERR_0B1_L1_S0_ANCHOR_MISMATCH", {"tag": context_tag, "ret_status": status, "ret_cid": res.get("selected_cid"), "exp_cid": exp_cid})
            if res.get("compatible_classes") != [exp_cls]:
                raise HardStopError("ERR_0B1_L1_S0_COMPAT_LIST_MISMATCH", {"tag": context_tag})
            Rc_lib, tc_lib = np.asarray(exp_c["R"], dtype=np.float64), np.asarray(exp_c["t"], dtype=np.float64)
            if float(np.max(np.abs(Rm_top - Rc_lib))) > 1e-9 or float(np.max(np.abs(tm_top - tc_lib))) > 1e-9:
                raise HardStopError("ERR_0B1_L1_S0_POSE_MISMATCH", {"tag": context_tag})
            return {"verified": True, "n_modes_checked": 1, "max_mode_viol": 0.0}

        compat_by_cls: Dict[str, Tuple[float, float, int, Dict[str, Any]]] = {}
        n_compat = 0
        for c in cands:
            Rc = np.asarray(c["R"], dtype=np.float64)
            tc = np.asarray(c["t"], dtype=np.float64)
            max_viol = 0.0
            sq_res = 0.0
            for r in restraints:
                viol = restraint_violation(r, P, R_local, Rc, tc)
                if viol > max_viol:
                    max_viol = viol
                if r["kind"] in ("dist_exact", "half_sq_dist", "sq_dist"):
                    diff = evaluate_restraint_value(r, P, R_local, Rc, tc) - float(r["value"])
                    sq_res += diff * diff
                else:
                    sq_res += viol * viol
            if max_viol <= FEAS_EPS:
                n_compat += 1
                cls = str(c["equiv_class"])
                d_com = float(np.linalg.norm((tc + Rc @ r_cent) - p_cent))
                key = (round(sq_res, 10), round(d_com, 10), _verifier_cand_prio(c))
                if cls not in compat_by_cls or key < (compat_by_cls[cls][0], compat_by_cls[cls][1], compat_by_cls[cls][2]):
                    compat_by_cls[cls] = (key[0], key[1], key[2], c)
        exp_classes = sorted(compat_by_cls.keys())
        if not _is_exact_int(bud.get("n_compatible_candidates"), n_compat):
            raise HardStopError("ERR_0B1_L1_BUDGET_COMPAT_MISMATCH", {"tag": context_tag, "ret": bud.get("n_compatible_candidates"), "exp": n_compat})
        if len(exp_classes) == 0:
            if status != "REFUSED_INFEASIBLE" or (res.get("compatible_classes") or []) != []:
                raise HardStopError("ERR_0B1_L1_EXPECTED_REFUSED", {"tag": context_tag, "ret_status": status})
        elif len(exp_classes) > 1:
            if status != "AMBIGUOUS_MULTI_CLASS" or sorted(str(x) for x in (res.get("compatible_classes") or [])) != exp_classes:
                raise HardStopError("ERR_0B1_L1_EXPECTED_AMBIGUOUS", {"tag": context_tag, "ret_status": status, "ret_cc": res.get("compatible_classes"), "exp_cc": exp_classes})
        else:
            exp_cls = exp_classes[0]
            exp_c = compat_by_cls[exp_cls][3]
            exp_cid = str(exp_c["cid"])
            if status != "UNIQUE_POSE" or str(res.get("selected_cid")) != exp_cid or str(res.get("selected_class")) != exp_cls or res.get("compatible_classes") != [exp_cls]:
                raise HardStopError("ERR_0B1_L1_EXPECTED_UNIQUE_MISMATCH", {"tag": context_tag, "ret_status": status, "ret_cid": res.get("selected_cid"), "exp_cid": exp_cid})
            Rc_lib, tc_lib = np.asarray(exp_c["R"], dtype=np.float64), np.asarray(exp_c["t"], dtype=np.float64)
            if float(np.max(np.abs(Rm_top - Rc_lib))) > 1e-9 or float(np.max(np.abs(tm_top - tc_lib))) > 1e-9:
                raise HardStopError("ERR_0B1_L1_POSE_NOT_FROM_LIBRARY", {"tag": context_tag})
        return {"verified": True, "n_modes_checked": len(exp_classes), "max_mode_viol": 0.0}

    # ---------------- LAYER 2 FULL MODE, BUDGET, TOP-LEVEL, & DISJOINTNESS CHECK ----------------
    modes = res.get("proposed_modes")
    if not isinstance(modes, list):
        raise HardStopError("ERR_0B1_L2_MISSING_MODES_LIST", {"tag": context_tag})
    if not _is_exact_int(res.get("n_clusters"), len(modes)):
        raise HardStopError("ERR_0B1_L2_MODE_COUNT_MISMATCH", {"tag": context_tag, "len": len(modes), "n_clusters": res.get("n_clusters")})

    # Complete L2 budget validation BEFORE ANY early return (closing Codex #1 §383.2!)
    bud = res.get("budget")
    if not isinstance(bud, dict):
        raise HardStopError("ERR_0B1_L2_MISSING_BUDGET", {"tag": context_tag})
    exp_max_lm_iters = L2_LM_STAGE1_ITERS + L2_LM_STAGE2_POLISH_ITERS
    if not _is_exact_int(bud.get("max_grid_starts_ceiling"), L2_GRID_N_ROT):
        raise HardStopError("ERR_0B1_L2_BUDGET_GRID_CEILING_MISMATCH", {"tag": context_tag, "ret": bud.get("max_grid_starts_ceiling"), "exp": L2_GRID_N_ROT})
    if not _is_exact_int(bud.get("max_lm_iters_per_start"), exp_max_lm_iters):
        raise HardStopError("ERR_0B1_L2_BUDGET_LM_ITERS_CEILING_MISMATCH", {"tag": context_tag, "ret": bud.get("max_lm_iters_per_start"), "exp": exp_max_lm_iters})
    for bk in ("n_grid_starts", "n_trilateration_proposals", "n_nullspace_probes", "n_lm_runs", "n_feasible_raw"):
        if not _is_nonneg_int(bud.get(bk)):
            raise HardStopError("ERR_0B1_L2_BUDGET_INVALID_INT_FIELD", {"tag": context_tag, "field": bk, "ret": bud.get(bk)})
    n_grid_s = bud["n_grid_starts"]
    n_tril_s = bud["n_trilateration_proposals"]
    n_null_s = bud["n_nullspace_probes"]
    n_lm_s = bud["n_lm_runs"]
    n_feas_s = bud["n_feasible_raw"]

    if restraints is None:
        if (n_grid_s, n_tril_s, n_null_s, n_lm_s, n_feas_s) != (0, 0, 0, 0, 1) or bud.get("unused_search_reason") != "NO_OBSERVATIONS_S0_ANCHOR":
            raise HardStopError("ERR_0B1_L2_S0_BUDGET_MISMATCH", {"tag": context_tag, "budget": bud})
    elif len(restraints) == 0:
        if (n_grid_s, n_tril_s, n_null_s, n_lm_s, n_feas_s) != (0, 0, 0, 0, 0):
            raise HardStopError("ERR_0B1_L2_EMPTY_BUDGET_MISMATCH", {"tag": context_tag, "budget": bud})
    else:
        exp_proof_code = check_analytical_restraint_contradiction(restraints, P, R_local, feas_eps=FEAS_EPS)
        if exp_proof_code is not None:
            if status != "REFUSED_INFEASIBLE" or res.get("infeasibility_kind") != exp_proof_code or len(modes) != 0:
                raise HardStopError("ERR_0B1_L2_PROVEN_CONTRADICTION_MISMATCH", {"tag": context_tag, "status": status, "ret_kind": res.get("infeasibility_kind"), "exp_kind": exp_proof_code, "n_modes": len(modes)})
            if (n_grid_s, n_tril_s, n_null_s, n_lm_s, n_feas_s) != (0, 0, 0, 0, 0):
                raise HardStopError("ERR_0B1_L2_CONTRADICTION_BUDGET_NONZERO", {"tag": context_tag, "budget": bud})
        else:
            if n_grid_s != L2_GRID_N_ROT:
                raise HardStopError("ERR_0B1_L2_BUDGET_GRID_STARTS_MISMATCH", {"tag": context_tag, "ret": n_grid_s, "exp": L2_GRID_N_ROT})
            if n_lm_s != n_grid_s + n_tril_s + n_null_s:
                raise HardStopError("ERR_0B1_L2_BUDGET_LM_SUM_MISMATCH", {"tag": context_tag, "n_lm_runs": n_lm_s, "sum_parts": n_grid_s + n_tril_s + n_null_s})
            if status == "REFUSED_INFEASIBLE":
                if res.get("infeasibility_kind") != "NO_FEASIBLE_SOLUTION_FOUND_WITHIN_BUDGET" or n_null_s != 0 or n_feas_s != 0 or len(modes) != 0:
                    raise HardStopError("ERR_0B1_L2_EXHAUSTED_BUDGET_OR_KIND_MISMATCH", {"tag": context_tag, "kind": res.get("infeasibility_kind"), "budget": bud, "n_modes": len(modes)})
            else:
                if n_feas_s < len(modes) or n_feas_s > n_lm_s:
                    raise HardStopError("ERR_0B1_L2_BUDGET_FEASIBLE_BOUNDS_MISMATCH", {"tag": context_tag, "n_clusters": len(modes), "n_feasible_raw": n_feas_s, "n_lm_runs": n_lm_s})

    n_modes_checked = 0
    max_mode_viol = 0.0
    parsed_modes: List[Tuple[np.ndarray, np.ndarray]] = []
    for m_idx, md in enumerate(modes):
        n_modes_checked += 1
        Rm = np.asarray(md["R"], dtype=np.float64)
        tm = np.asarray(md["t"], dtype=np.float64)
        vm = validate_so3(Rm, EPS_ORTHO, EPS_DET)
        if not vm["ok"]:
            raise HardStopError("ERR_0B1_L2_MODE_INVALID_SO3", {"tag": context_tag, "mode_idx": m_idx, "v": vm})
        if not in_omega_ball(tm, p_cent, omega_radius):
            raise HardStopError("ERR_0B1_L2_MODE_OUTSIDE_OMEGA", {"tag": context_tag, "mode_idx": m_idx})
        if restraints is not None:
            mvm = max((restraint_violation(r, P, R_local, Rm, tm) for r in restraints), default=0.0)
            max_mode_viol = max(max_mode_viol, mvm)
            if mvm > FEAS_EPS:
                raise HardStopError("ERR_0B1_L2_MODE_INFEASIBLE", {"tag": context_tag, "mode_idx": m_idx, "max_viol": mvm})
        parsed_modes.append((Rm, tm))

    if restraints is None:
        Q_P, c_P = canonical_pca_frame(P)
        Q_R, c_R = canonical_pca_frame(R_local)
        R0_exp = project_so3(Q_P @ Q_R.T)
        t0_exp = project_into_omega_ball(c_P - R0_exp @ c_R, c_P, omega_radius)
        if status != "UNIQUE_POSE" or len(parsed_modes) != 1:
            raise HardStopError("ERR_0B1_L2_S0_BAD_STATUS_OR_MODES", {"tag": context_tag, "status": status, "n_modes": len(parsed_modes)})
        Rm0, tm0 = parsed_modes[0]
        if float(np.max(np.abs(Rm_top - Rm0))) > 1e-9 or float(np.max(np.abs(tm_top - tm0))) > 1e-9:
            raise HardStopError("ERR_0B1_L2_TOP_MODE_MISMATCH", {"tag": context_tag})
        if rot_angle_deg(Rm_top, R0_exp) > 1e-4 or float(np.linalg.norm(tm_top - t0_exp)) > 1e-8:
            raise HardStopError("ERR_0B1_L2_S0_ANCHOR_MISMATCH", {"tag": context_tag, "rot_diff_deg": rot_angle_deg(Rm_top, R0_exp), "t_diff": float(np.linalg.norm(tm_top - t0_exp))})
        return {"verified": True, "n_modes_checked": n_modes_checked, "max_mode_viol": max_mode_viol}

    if len(restraints) == 0:
        if status != "AMBIGUOUS_MULTI_CLASS" or len(parsed_modes) != 0 or res.get("ambiguity_reason") != "EMPTY_RESTRAINTS_CONTINUOUS_MANIFOLD":
            raise HardStopError("ERR_0B1_L2_EMPTY_RESTRAINTS_BAD_STATUS", {"tag": context_tag, "status": status, "n_modes": len(parsed_modes), "reason": res.get("ambiguity_reason")})
        return {"verified": True, "n_modes_checked": 0, "max_mode_viol": 0.0}

    has_disjoint = False
    for i in range(len(parsed_modes)):
        for j in range(i + 1, len(parsed_modes)):
            if poses_disjoint_under_symmetry(
                parsed_modes[i][0], parsed_modes[i][1],
                parsed_modes[j][0], parsed_modes[j][1],
                sym_ops=eff_sym, sep_t=DUAL_SEP_T, sep_deg=DUAL_SEP_DEG,
            ):
                has_disjoint = True
                break
        if has_disjoint:
            break

    if status == "REFUSED_INFEASIBLE":
        if len(parsed_modes) != 0:
            raise HardStopError("ERR_0B1_L2_REFUSED_HAS_MODES", {"tag": context_tag, "len": len(parsed_modes)})
    elif status == "UNIQUE_POSE":
        if len(parsed_modes) == 0:
            raise HardStopError("ERR_0B1_L2_UNIQUE_EMPTY_MODES", {"tag": context_tag})
        if has_disjoint:
            raise HardStopError("ERR_0B1_L2_UNIQUE_WITH_DISJOINT_MODES", {"tag": context_tag, "n_modes": len(parsed_modes)})
        Rm0, tm0 = parsed_modes[0]
        if float(np.max(np.abs(Rm_top - Rm0))) > 1e-9 or float(np.max(np.abs(tm_top - tm0))) > 1e-9:
            raise HardStopError("ERR_0B1_L2_TOP_MODE_MISMATCH", {"tag": context_tag})
    elif status == "AMBIGUOUS_MULTI_CLASS":
        if len(parsed_modes) < 2 or not has_disjoint:
            raise HardStopError("ERR_0B1_L2_AMBIGUOUS_WITHOUT_DISJOINT_MODES", {"tag": context_tag, "n_modes": len(parsed_modes), "has_disjoint": has_disjoint})

    return {"verified": True, "n_modes_checked": n_modes_checked, "max_mode_viol": max_mode_viol}


def verify_full_0b2_output(
    res: Dict[str, Any],
    *,
    P: np.ndarray,
    P_w: np.ndarray,
    R_local: np.ndarray,
    R_w: np.ndarray,
    candidates: List[Dict[str, Any]],
    loc_restraints: List[Dict[str, Any]],
    I_work: Optional[np.ndarray],
    cov_work: Optional[np.ndarray],
    tau_infeas: float = TAU_INFEAS_CHI2_DOF,
    tau_near_deg: float = TAU_NEAR_DEG_SEP,
    tau_chi2_gap: float = TAU_CHI2_GAP,
    forbid_unique_hard_stop: bool = False,
    context_tag: str = "",
) -> Dict[str, Any]:
    """
    FULL INDEPENDENT GATE 0B-2 DECISION & NUISANCE-PARAMETER VERIFICATION (closing Codex #1 §377.2 #2!):
      - Independently recomputes exact loc-compatible candidates & equivalence classes (catching S_loc
        reporting a single valid class when >= 2 classes are compatible!).
      - When I_work is provided, independently recomputes EVERY loc-compatible class's coarse Debye
        curve + whitened nuisance fit, active set, dof_work, best chi2/dof, runner-up delta_pair &
        chi2_gap, threshold precedence decision, AND fitted nuisance parameters (alpha, beta0, beta1)
        STRICTLY BEFORE those parameters are frozen for one-shot q_hold evaluation!
    """
    status = str(res.get("status"))
    if status not in ("UNIQUE_POSE", "AMBIGUOUS_MULTI_CLASS", "REFUSED_INFEASIBLE"):
        raise HardStopError("ERR_0B2_UNKNOWN_STATUS", {"tag": context_tag, "status": status})
    if forbid_unique_hard_stop and status == "UNIQUE_POSE":
        raise HardStopError("ERR_0B2_COUNTEREXAMPLE_FALSE_UNIQUE", {"tag": context_tag})

    p_cent = np.mean(P, axis=0)
    r_cent = np.mean(R_local, axis=0)
    compat_cands: List[Dict[str, Any]] = []
    compat_classes_set = set()
    for c in candidates:
        Rc = np.asarray(c["R"], dtype=np.float64)
        tc = np.asarray(c["t"], dtype=np.float64)
        mv = max((restraint_violation(r, P, R_local, Rc, tc) for r in loc_restraints), default=0.0)
        if mv <= FEAS_EPS:
            compat_cands.append(c)
            compat_classes_set.add(str(c["equiv_class"]))
    exp_loc_classes = sorted(compat_classes_set)

    # Unconditional budget count verification against actual visible inputs (never hardcoding 4 classes!)
    bud = res.get("budget")
    if not isinstance(bud, dict):
        raise HardStopError("ERR_0B2_MISSING_BUDGET", {"tag": context_tag})
    exp_n_fits = 0 if (I_work is None or cov_work is None or len(exp_loc_classes) == 0) else len(compat_cands)
    if (
        not _is_exact_int(bud.get("n_candidates_evaluated"), len(candidates))
        or not _is_exact_int(bud.get("n_loc_compat_candidates"), len(compat_cands))
        or not _is_exact_int(bud.get("n_scat_fits"), exp_n_fits)
    ):
        raise HardStopError(
            "ERR_0B2_BUDGET_MISMATCH",
            {
                "tag": context_tag, "ret": bud,
                "exp": {"n_candidates_evaluated": len(candidates), "n_loc_compat_candidates": len(compat_cands), "n_scat_fits": exp_n_fits},
            },
        )

    # Unconditional non-unique null check for selected_cid, selected_class, R, and t!
    if status != "UNIQUE_POSE":
        if res.get("R") is not None or res.get("t") is not None or res.get("selected_cid") is not None or res.get("selected_class") is not None:
            raise HardStopError(
                "ERR_0B2_NONUNIQUE_HAS_SELECTION_OR_POSE",
                {"tag": context_tag, "status": status, "selected_cid": res.get("selected_cid"), "selected_class": res.get("selected_class")},
            )

    if len(exp_loc_classes) == 0:
        if status != "REFUSED_INFEASIBLE" or (res.get("compatible_classes") or []) != []:
            raise HardStopError("ERR_0B2_EXPECTED_LOC_REFUSED", {"tag": context_tag, "ret_status": status})
        return {"verified": True}

    if I_work is None or cov_work is None:
        if len(exp_loc_classes) == 1:
            scored = sorted(
                compat_cands,
                key=lambda x: (
                    round(float(np.linalg.norm((np.asarray(x["t"]) + np.asarray(x["R"]) @ r_cent) - p_cent)), 10),
                    _verifier_cand_prio(x),
                ),
            )
            c_win = scored[0]
            if status != "UNIQUE_POSE" or str(res.get("selected_cid")) != str(c_win["cid"]) or str(res.get("selected_class")) != exp_loc_classes[0] or res.get("compatible_classes") != [exp_loc_classes[0]]:
                raise HardStopError("ERR_0B2_SLOC_SINGLE_CLASS_MISMATCH", {"tag": context_tag, "ret_status": status})
            Rm, tm = np.asarray(res["R"], dtype=np.float64), np.asarray(res["t"], dtype=np.float64)
            if float(np.max(np.abs(Rm - np.asarray(c_win["R"], dtype=np.float64)))) > 1e-9 or float(np.max(np.abs(tm - np.asarray(c_win["t"], dtype=np.float64)))) > 1e-9:
                raise HardStopError("ERR_0B2_SLOC_POSE_MISMATCH", {"tag": context_tag})
        else:
            if status != "AMBIGUOUS_MULTI_CLASS":
                raise HardStopError("ERR_0B2_SLOC_MULTI_CLASS_MUST_BE_AMBIGUOUS", {"tag": context_tag, "ret_status": status, "n_loc_compat": len(exp_loc_classes)})
            if sorted(str(x) for x in (res.get("compatible_classes") or [])) != exp_loc_classes:
                raise HardStopError("ERR_0B2_SLOC_COMPAT_CLASSES_MISMATCH", {"tag": context_tag, "ret": res.get("compatible_classes"), "exp": exp_loc_classes})
        return {"verified": True}

    weights_all = np.concatenate([P_w, R_w])
    best_by_cls: Dict[str, Dict[str, Any]] = {}
    for c in compat_cands:
        Rc = np.asarray(c["R"], dtype=np.float64)
        tc = np.asarray(c["t"], dtype=np.float64)
        I_mod = debye_scattering(np.vstack([P, apply_pose(R_local, Rc, tc)]), weights_all, Q_WORK, SIGMA_WORK_FF)
        fit = whitened_nuisance_fit(I_work, I_mod, Q_WORK, cov_work)
        cls = str(c["equiv_class"])
        d_com = float(np.linalg.norm((tc + Rc @ r_cent) - p_cent))
        prio = _verifier_cand_prio(c)
        ckey = (round(fit["chi2"], 10), round(d_com, 10), prio)
        if cls not in best_by_cls or ckey < best_by_cls[cls]["_key"]:
            best_by_cls[cls] = {
                "_key": ckey, "chi2": float(fit["chi2"]), "cid": str(c["cid"]), "cls": cls,
                "R": Rc, "t": tc, "alpha": float(fit["alpha"]), "beta0": float(fit["beta0"]),
                "beta1": float(fit["beta1"]), "active_set": str(fit["active_set"]),
                "nuisance_dim": int(fit["nuisance_dim"]), "m_perp_bg": fit["m_perp_bg"],
            }
    ranked = sorted(best_by_cls.values(), key=lambda x: x["_key"])
    best = ranked[0]
    exp_dof = max(1, Q_WORK_N - best["nuisance_dim"])
    exp_c2_dof = best["chi2"] / float(exp_dof)
    if len(ranked) == 1:
        exp_delta: Optional[float] = None
        exp_gap: Optional[float] = None
    else:
        exp_delta = float(np.linalg.norm(best["m_perp_bg"] - ranked[1]["m_perp_bg"]))
        exp_gap = float(ranked[1]["chi2"] - best["chi2"])

    if exp_c2_dof > tau_infeas:
        exp_status = "REFUSED_INFEASIBLE"
    elif len(ranked) == 1:
        exp_status = "UNIQUE_POSE"
    elif (exp_delta is not None and exp_delta <= tau_near_deg) or (exp_gap is not None and exp_gap <= tau_chi2_gap):
        exp_status = "AMBIGUOUS_MULTI_CLASS"
    else:
        exp_status = "UNIQUE_POSE"

    if status != exp_status:
        raise HardStopError("ERR_0B2_DECISION_STATUS_MISMATCH", {"tag": context_tag, "ret_status": status, "exp_status": exp_status, "exp_c2_dof": exp_c2_dof, "exp_delta": exp_delta, "exp_gap": exp_gap})
    if (not _is_exact_int(res.get("dof_work"), exp_dof)) or str(res.get("nuisance_active_set")) != best["active_set"]:
        raise HardStopError("ERR_0B2_DOF_OR_ACTIVESET_MISMATCH", {"tag": context_tag, "ret_dof": res.get("dof_work"), "exp_dof": exp_dof, "ret_as": res.get("nuisance_active_set"), "exp_as": best["active_set"]})
    if res.get("chi2_per_dof") is None or abs(float(res["chi2_per_dof"]) - exp_c2_dof) > 1e-6:
        raise HardStopError("ERR_0B2_CHI2_MISMATCH", {"tag": context_tag, "recomp": exp_c2_dof, "ret": res.get("chi2_per_dof")})
    if exp_delta is None:
        if res.get("delta_pair") is not None or res.get("chi2_gap") is not None:
            raise HardStopError("ERR_0B2_SINGLE_CLASS_SEP_NOT_NONE", {"tag": context_tag})
    else:
        if res.get("delta_pair") is None or abs(float(res["delta_pair"]) - exp_delta) > 1e-6:
            raise HardStopError("ERR_0B2_DELTA_PAIR_MISMATCH", {"tag": context_tag, "recomp": exp_delta, "ret": res.get("delta_pair")})
        if res.get("chi2_gap") is None or abs(float(res["chi2_gap"]) - exp_gap) > 1e-6:
            raise HardStopError("ERR_0B2_CHI2_GAP_MISMATCH", {"tag": context_tag, "recomp": exp_gap, "ret": res.get("chi2_gap")})

    if exp_status == "UNIQUE_POSE":
        if str(res.get("selected_cid")) != best["cid"] or str(res.get("selected_class")) != best["cls"] or res.get("compatible_classes") != [best["cls"]]:
            raise HardStopError("ERR_0B2_UNIQUE_SELECTION_MISMATCH", {"tag": context_tag, "ret_cid": res.get("selected_cid"), "exp_cid": best["cid"], "ret_cls": res.get("selected_class"), "exp_cls": best["cls"]})
        Rm = np.asarray(res["R"], dtype=np.float64)
        tm = np.asarray(res["t"], dtype=np.float64)
        v = validate_so3(Rm, EPS_ORTHO, EPS_DET)
        if not v["ok"]:
            raise HardStopError("ERR_0B2_INVALID_SO3", {"tag": context_tag, "v": v})
        if float(np.max(np.abs(Rm - best["R"]))) > 1e-9 or float(np.max(np.abs(tm - best["t"]))) > 1e-9:
            raise HardStopError("ERR_0B2_POSE_NOT_FROM_LIBRARY", {"tag": context_tag})
        for k_ret, val_exp in (("fitted_alpha", best["alpha"]), ("fitted_beta0", best["beta0"]), ("fitted_beta1", best["beta1"])):
            if res.get(k_ret) is None or abs(float(res[k_ret]) - val_exp) > 1e-6 * max(1.0, abs(val_exp)):
                raise HardStopError("ERR_0B2_FITTED_NUISANCE_PARAM_MISMATCH", {"tag": context_tag, "param": k_ret, "recomp": val_exp, "ret": res.get(k_ret)})
    else:
        if res.get("R") is not None or res.get("t") is not None or res.get("selected_class") is not None:
            raise HardStopError("ERR_0B2_NONUNIQUE_HAS_POSE", {"tag": context_tag, "status": status})
        if exp_status == "AMBIGUOUS_MULTI_CLASS" and sorted(str(x) for x in (res.get("compatible_classes") or [])) != exp_loc_classes:
            raise HardStopError("ERR_0B2_AMBIGUOUS_COMPAT_CLASSES_MISMATCH", {"tag": context_tag, "ret": res.get("compatible_classes"), "exp": exp_loc_classes})
        if exp_status == "REFUSED_INFEASIBLE" and (res.get("compatible_classes") or []) != []:
            raise HardStopError("ERR_0B2_REFUSED_HAS_COMPAT_CLASSES", {"tag": context_tag})
    return {"verified": True, "verified_nuisance_params": (best["alpha"], best["beta0"], best["beta1"])}


def _score_verified_pose(res: Dict[str, Any], R_true: np.ndarray, t_true: np.ndarray, sym_ops: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if res["status"] != "UNIQUE_POSE" or res["R"] is None or res["t"] is None:
        return {"hit": 0, "t_err": None, "rot_err_deg": None}
    m = same_transform_pose_match(np.asarray(res["R"], dtype=np.float64), np.asarray(res["t"], dtype=np.float64), R_true, t_true, sym_ops=sym_ops, tol_t=POS_TOL_T, tol_deg=POS_TOL_DEG)
    return {"hit": 1 if m["matched"] else 0, "t_err": round(float(m["t_err"]), 6), "rot_err_deg": round(float(m["rot_err_deg"]), 6)}


def build_coplanar_oxy_counterexample(h: float = 0.4 * SCALE_L, L: float = SCALE_L) -> Dict[str, Any]:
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

    det_pos, det_neg = _det_6x6(t_pos), _det_6x6(t_neg)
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

    mob_p, mob_n = apply_pose(R_loc, R_id, t_pos), apply_pose(R_loc, R_id, t_neg)
    if float(np.max(np.abs(np.linalg.norm(P[:, None, :] - mob_p[None, :, :], axis=-1) - np.linalg.norm(P[:, None, :] - mob_n[None, :, :], axis=-1)))) >= 1e-12:
        raise RuntimeError("ERR_OXY_9DIST_ASYMMETRY")

    return {"P": P, "R_local": R_loc, "R_pos": R_id, "t_pos": t_pos, "R_neg": R_id, "t_neg": t_neg, "h": h, "det_pos": det_pos, "det_neg": det_neg, "restraints": restraints}


def build_physical_c2_symmetry_fixture(L: float = SCALE_L) -> Dict[str, Any]:
    R_c2 = axis_angle_to_so3([0.0, 0.0, 1.0], math.pi)
    P_dup = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.6 * L], [0.7 * L, 0.0, 0.2 * L], [0.0, 0.7 * L, -0.3 * L]], dtype=np.float64)
    R_dup_local = np.array([[0.4 * L, 0.0, 0.0], [-0.4 * L, 0.0, 0.0], [0.0, 0.0, 0.5 * L], [0.0, 0.0, -0.5 * L]], dtype=np.float64)
    t_dup = np.array([0.0, 0.0, 0.3 * L], dtype=np.float64)

    phys_3a = verify_physical_body_symmetry(R_dup_local, R_c2, np.zeros(3), marker_types=["A", "A", "B", "C"])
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
    return {"P": P_dup, "R_local": R_dup_local, "R_id": np.eye(3, dtype=np.float64), "R_c2": R_c2, "t_dup": t_dup, "restraints": rests_dup, "sym_ops_c2": sym_ops_c2, "phys_3a_verif": phys_3a, "phys_3b_verif": phys_3b}


def _compute_noisefree_hetero_curve(P: np.ndarray, P_w: np.ndarray, R_loc: np.ndarray, R_w: np.ndarray, R: np.ndarray, t: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    sub_c, sub_w = expand_complex_subbeads_equivariant(P, P_w, R_loc, R_w, R, t, delta=SUBBEAD_DELTA)
    return debye_scattering(sub_c, sub_w, q_grid, sigma_ff=SIGMA_SUB_TRUE)


def _draw_noisy_scattering_from_clean(
    rng_noise: np.random.Generator,
    I_clean_full: np.ndarray,
    *,
    alpha_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Draw scale/background + single AR(1) noise realization strictly from a dedicated noise RNG stream."""
    a_val = float(alpha_override if alpha_override is not None else rng_noise.uniform(SCAT_ALPHA_MIN, SCAT_ALPHA_MAX))
    b0 = float(rng_noise.uniform(-SCAT_BETA0_FRAC_MAX, SCAT_BETA0_FRAC_MAX) * I_clean_full[0])
    b1 = float(rng_noise.uniform(-SCAT_BETA1_FRAC_MAX, SCAT_BETA1_FRAC_MAX) * I_clean_full[0])
    I_sig = a_val * I_clean_full + b0 + b1 * Q_FULL
    cov_true_full = build_ar1_cov(I_clean_full * a_val, rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
    L_c = np.linalg.cholesky(cov_true_full)
    I_obs = I_sig + (L_c @ rng_noise.normal(size=Q_FULL.shape[0]))
    cov_work_obs = build_ar1_cov(I_obs[:Q_WORK_N], rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
    return {"I_sig": I_sig, "I_obs": I_obs, "cov_work_obs": cov_work_obs, "alpha": a_val, "b0": b0, "b1": b1}


# ============================================================================
# Section 1: Isolation, Non-Leakage, Equivariance (Incl. u=30 & cid-tie), Seccomp
# ============================================================================

def run_section1_isolation_suite(
    ns: str,
    *,
    sealed_vault_sentinel: Optional[Path] = None,
    inject_fault: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Returns (deterministic_sec1_dict, operational_vault_audit_dict).
    Separating operational vault audit ensures deterministic_payload is bit-identical across
    root_sealed_vault and unprivileged_nobody_replay while honestly reporting TESTED vs SKIPPED!
    """
    rng = np.random.default_rng(derive_seed(ns, "sec1", "master_v3"))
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

    # 2. Analytical contradiction prover vs FEAS_EPS unified boundary check (Codex #1 §375.3 #3!)
    P_b, R_b = gen_nondegenerate_phantom(rng)
    r_boundary = [
        {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.0, "tol": 0.001},
        {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.002000001, "tol": 0.001},
    ]
    r_strict_contra = [
        {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.0, "tol": 0.001},
        {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.003, "tol": 0.001},
    ]
    chk_bnd_ok = (check_analytical_restraint_contradiction(r_boundary, P_b, R_b, feas_eps=FEAS_EPS) is None)
    chk_con_ok = (check_analytical_restraint_contradiction(r_strict_contra, P_b, R_b, feas_eps=FEAS_EPS) == "PROVEN_PAIRWISE_CONTRADICTION")
    checks["analytical_numerical_feas_eps_alignment"] = {
        "boundary_5_vs_5p002000001_not_falsely_contradicted": chk_bnd_ok,
        "strict_5_vs_5p003_proven_contradiction": chk_con_ok,
        "pass": chk_bnd_ok and chk_con_ok,
    }

    # 3. Byte-exact hidden-truth replacement: Gate 0B-1 Layer 1 & Layer 2
    P, R_loc = gen_nondegenerate_phantom(rng)
    cands, _, R_t1, t_t1, t_cls1 = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
    rests_l1 = [
        {"kind": "dist_exact", "p_idx": i, "r_idx": i, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": i, "r_idx": i}, P, R_loc, R_t1, t_t1), "tol": 0.05 * SCALE_L}
        for i in range(6)
    ]
    p1a = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": list(rests_l1), "hidden_cls": t_cls1})
    p1b = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": list(rests_l1), "hidden_cls": "MUTATED"})
    o1a, o1b = invoke_blind_worker(p1a), invoke_blind_worker(p1b)
    checks["byte_exact_hidden_truth_0b1_layer1"] = {
        "input_bytes_identical": canonical_json_bytes(p1a) == canonical_json_bytes(p1b),
        "output_sha_identical": o1a["det_result_sha256"] == o1b["det_result_sha256"],
        "trajectory_digest_identical": o1a["deterministic_result"]["trajectory_digest"] == o1b["deterministic_result"]["trajectory_digest"],
        "pass": canonical_json_bytes(p1a) == canonical_json_bytes(p1b) and o1a["det_result_sha256"] == o1b["det_result_sha256"] and o1a["deterministic_result"]["trajectory_digest"] == o1b["deterministic_result"]["trajectory_digest"],
    }

    R_t2, t_t2 = random_so3(rng), rng.uniform(-L2_MAIN_DRAW_T_BOX, L2_MAIN_DRAW_T_BOX, size=3)
    rests_12 = [
        {"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t2, t_t2), "tol": 1e-4 * SCALE_L}
        for pi in range(4) for rj in range(3)
    ]
    p1l2a = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests_12, "domain_radius": OMEGA_L2_RADIUS, "hidden_R": R_t2})
    p1l2b = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests_12, "domain_radius": OMEGA_L2_RADIUS, "hidden_R": random_so3(rng)})
    o1l2a, o1l2b = invoke_blind_worker(p1l2a), invoke_blind_worker(p1l2b)
    checks["byte_exact_hidden_truth_0b1_layer2"] = {
        "input_bytes_identical": canonical_json_bytes(p1l2a) == canonical_json_bytes(p1l2b),
        "output_sha_identical": o1l2a["det_result_sha256"] == o1l2b["det_result_sha256"],
        "trajectory_digest_identical": o1l2a["deterministic_result"]["trajectory_digest"] == o1l2b["deterministic_result"]["trajectory_digest"],
        "pass": canonical_json_bytes(p1l2a) == canonical_json_bytes(p1l2b) and o1l2a["det_result_sha256"] == o1l2b["det_result_sha256"] and o1l2a["deterministic_result"]["trajectory_digest"] == o1l2b["deterministic_result"]["trajectory_digest"],
    }

    # 4. Byte-exact held-out q_hold replacement: Gate 0B-2
    P_w, R_w = np.ones(P.shape[0], dtype=np.float64), np.ones(R_loc.shape[0], dtype=np.float64)
    I_cl2 = _compute_noisefree_hetero_curve(P, P_w, R_loc, R_w, R_t1, t_t1, Q_FULL)
    sim2 = _draw_noisy_scattering_from_clean(rng, I_cl2)
    I_full_a, I_full_b = sim2["I_obs"].copy(), sim2["I_obs"].copy()
    I_full_b[Q_WORK_N:] = -9999.0 * I_full_b[Q_WORK_N:] + 12345.0
    p2a = _serialize_0b2_blind({"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": list(rests_l1[:2]), "I_full": I_full_a, "cov_work": sim2["cov_work_obs"]}, include_scattering=True)
    p2b = _serialize_0b2_blind({"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": list(rests_l1[:2]), "I_full": I_full_b, "cov_work": sim2["cov_work_obs"]}, include_scattering=True)
    o2a, o2b = invoke_blind_worker(p2a), invoke_blind_worker(p2b)
    checks["byte_exact_qhold_isolation_0b2"] = {
        "input_bytes_identical": canonical_json_bytes(p2a) == canonical_json_bytes(p2b),
        "output_sha_identical": o2a["det_result_sha256"] == o2b["det_result_sha256"],
        "trajectory_digest_identical": o2a["deterministic_result"]["trajectory_digest"] == o2b["deterministic_result"]["trajectory_digest"],
        "pass": canonical_json_bytes(p2a) == canonical_json_bytes(p2b) and o2a["det_result_sha256"] == o2b["det_result_sha256"] and o2a["deterministic_result"]["trajectory_digest"] == o2b["deterministic_result"]["trajectory_digest"],
    }

    # 5. Byte-exact Gate 0B-3 pre-commit & post-commit + pure stdlib (zero NumPy)
    compat_c3 = [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}]
    cat_3 = [
        {"probe_id": "probe_00", "priority_rank": 0, "cand_intervals": {"cand_00": ["1/1", "2/1"], "cand_01": ["1/1", "2/1"]}},
        {"probe_id": "probe_01", "priority_rank": 1, "cand_intervals": {"cand_00": ["1/1", "2/1"], "cand_01": ["5/1", "6/1"]}},
    ]
    p3a = _serialize_0b3_commit_blind({"compat_candidates": compat_c3, "blind_catalog": cat_3, "hidden_world": "POS"})
    p3b = _serialize_0b3_commit_blind({"compat_candidates": compat_c3, "blind_catalog": cat_3, "hidden_world": "NEG"})
    c3a, c3b = invoke_blind_worker(p3a), invoke_blind_worker(p3b)
    p3d = {"task": "gate0b3_decode", "frozen_state": c3a["deterministic_result"]["frozen_state"], "y_obs": "3/2"}
    d3a, d3b = invoke_blind_worker(p3d), invoke_blind_worker(p3d)
    pure_stdlib = (not c3a["runtime_env_audit"]["numpy_loaded"]) and (not d3a["runtime_env_audit"]["numpy_loaded"])
    checks["byte_exact_0b3_commit_and_decode"] = {
        "input_bytes_identical": canonical_json_bytes(p3a) == canonical_json_bytes(p3b),
        "commit_sha_identical": c3a["det_result_sha256"] == c3b["det_result_sha256"],
        "trajectory_digest_identical": c3a["deterministic_result"]["trajectory_digest"] == c3b["deterministic_result"]["trajectory_digest"],
        "decode_sha_identical": d3a["det_result_sha256"] == d3b["det_result_sha256"],
        "pure_stdlib_zero_numpy": pure_stdlib,
        "pass": canonical_json_bytes(p3a) == canonical_json_bytes(p3b) and c3a["det_result_sha256"] == c3b["det_result_sha256"] and d3a["det_result_sha256"] == d3b["det_result_sha256"] and pure_stdlib,
    }

    # 6. Full SE(3) Equivariance INCLUDING LARGE TRANSLATION u=(30,-25,40) (closing Codex #1 §375.3 #4!)
    # + Marker/Candidate/Class Relabeling Equivariance on L1 & L2 (BOTH S_loc AND S0!)
    Q = random_so3(rng)
    u_large = np.array([30.0, -25.0, 40.0], dtype=np.float64)
    p_perm = rng.permutation(P.shape[0])
    r_perm = rng.permutation(R_loc.shape[0])
    inv_p = {int(p_perm[i]): i for i in range(P.shape[0])}
    inv_r = {int(r_perm[j]): j for j in range(R_loc.shape[0])}
    P_tr = apply_pose(P[p_perm], Q, u_large)
    R_loc_tr = R_loc[r_perm]

    cand_perm = rng.permutation(len(cands))
    cls_list = sorted({c["equiv_class"] for c in cands})
    cls_relabel_perm = rng.permutation(len(cls_list))
    cls_relabel_map = {cls_list[i]: f"EC_R_{int(cls_relabel_perm[i]):03d}" for i in range(len(cls_list))}
    cands_tr = []
    for new_i, old_i in enumerate(cand_perm):
        c = cands[int(old_i)]
        Rc_tr, tc_tr = compose_rigid(Q, u_large, np.asarray(c["R"]), np.asarray(c["t"]))
        cands_tr.append({"cid": f"cand_r_{new_i:02d}", "equiv_class": cls_relabel_map[c["equiv_class"]], "priority_rank": int(c["priority_rank"]), "R": Rc_tr.tolist(), "t": tc_tr.tolist()})

    rests_l1_tr = [dict(r, p_idx=inv_p[r["p_idx"]], r_idx=inv_r[r["r_idx"]]) for r in rests_l1]
    rests_12_tr = [dict(r, p_idx=inv_p[r["p_idx"]], r_idx=inv_r[r["r_idx"]]) for r in rests_12]

    l1_loc_a = o1a["deterministic_result"]
    l1_loc_b = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "candidates": cands_tr, "restraints": rests_l1_tr})["deterministic_result"]
    R_l1b, t_l1b = invert_common_rigid(Q, u_large, np.asarray(l1_loc_b["R"]), np.asarray(l1_loc_b["t"]))
    l1_loc_tdiff, l1_loc_rdiff = float(np.linalg.norm(t_l1b - np.asarray(l1_loc_a["t"]))), rot_angle_deg(R_l1b, np.asarray(l1_loc_a["R"]))

    l1_s0_a = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": cands, "restraints": None})["deterministic_result"]
    l1_s0_b = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "candidates": cands_tr, "restraints": None})["deterministic_result"]
    R_l1s0b, t_l1s0b = invert_common_rigid(Q, u_large, np.asarray(l1_s0_b["R"]), np.asarray(l1_s0_b["t"]))
    l1_s0_tdiff, l1_s0_rdiff = float(np.linalg.norm(t_l1s0b - np.asarray(l1_s0_a["t"]))), rot_angle_deg(R_l1s0b, np.asarray(l1_s0_a["R"]))

    l2_loc_a = o1l2a["deterministic_result"]
    l2_loc_b = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "domain_radius": OMEGA_L2_RADIUS, "restraints": rests_12_tr})["deterministic_result"]
    R_l2b, t_l2b = invert_common_rigid(Q, u_large, np.asarray(l2_loc_b["R"]), np.asarray(l2_loc_b["t"]))
    l2_loc_tdiff, l2_loc_rdiff = float(np.linalg.norm(t_l2b - np.asarray(l2_loc_a["t"]))), rot_angle_deg(R_l2b, np.asarray(l2_loc_a["R"]))

    l2_s0_a = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "domain_radius": OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
    l2_s0_b = invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_tr.tolist(), "R_local_coords": R_loc_tr.tolist(), "scale_L": SCALE_L, "domain_radius": OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
    R_l2s0b, t_l2s0b = invert_common_rigid(Q, u_large, np.asarray(l2_s0_b["R"]), np.asarray(l2_s0_b["t"]))
    l2_s0_tdiff, l2_s0_rdiff = float(np.linalg.norm(t_l2s0b - np.asarray(l2_s0_a["t"]))), rot_angle_deg(R_l2s0b, np.asarray(l2_s0_a["R"]))

    # Exact Codex #1 §375.3 #4 twin-centroid (+/-1.5, 0, 0) cid-swap invariance check!
    c_twin_a = [
        {"cid": "cand_00", "equiv_class": "EC_00", "priority_rank": 0, "R": np.eye(3).tolist(), "t": [1.5, 0.0, 0.0]},
        {"cid": "cand_01", "equiv_class": "EC_01", "priority_rank": 1, "R": np.eye(3).tolist(), "t": [-1.5, 0.0, 0.0]},
    ]
    c_twin_b = [
        {"cid": "cand_00", "equiv_class": "EC_91", "priority_rank": 1, "R": np.eye(3).tolist(), "t": [-1.5, 0.0, 0.0]},
        {"cid": "cand_01", "equiv_class": "EC_90", "priority_rank": 0, "R": np.eye(3).tolist(), "t": [1.5, 0.0, 0.0]},
    ]
    tw_a = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": c_twin_a, "restraints": None})["deterministic_result"]
    tw_b = invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": SCALE_L, "candidates": c_twin_b, "restraints": None})["deterministic_result"]
    twin_cid_swap_ok = (tw_a["t"] == tw_b["t"] == [1.5, 0.0, 0.0])

    checks["equivariance_0b1_l1_and_l2_large_u_and_cid_tie"] = {
        "u_large": u_large.tolist(),
        "l1_loc_class_equiv": cls_relabel_map[l1_loc_a["selected_class"]] == l1_loc_b["selected_class"],
        "l1_loc_t_diff": l1_loc_tdiff, "l1_loc_rot_diff_deg": l1_loc_rdiff,
        "l1_s0_class_equiv": cls_relabel_map[l1_s0_a["selected_class"]] == l1_s0_b["selected_class"],
        "l1_s0_t_diff": l1_s0_tdiff, "l1_s0_rot_diff_deg": l1_s0_rdiff,
        "l2_loc_t_diff": l2_loc_tdiff, "l2_loc_rot_diff_deg": l2_loc_rdiff,
        "l2_s0_t_diff": l2_s0_tdiff, "l2_s0_rot_diff_deg": l2_s0_rdiff,
        "l1_s0_twin_centroid_cid_swap_invariant": twin_cid_swap_ok,
        "pass": (
            cls_relabel_map[l1_loc_a["selected_class"]] == l1_loc_b["selected_class"]
            and l1_loc_tdiff <= 1e-3 and l1_loc_rdiff <= 0.05
            and cls_relabel_map[l1_s0_a["selected_class"]] == l1_s0_b["selected_class"]
            and l1_s0_tdiff <= 1e-3 and l1_s0_rdiff <= 0.05
            and l2_loc_a["status"] == "UNIQUE_POSE" and l2_loc_b["status"] == "UNIQUE_POSE"
            and l2_loc_tdiff <= 1e-3 and l2_loc_rdiff <= 0.05
            and l2_s0_tdiff <= 1e-3 and l2_s0_rdiff <= 0.05
            and twin_cid_swap_ok
        ),
    }

    # 7. Gate 0B-2 Equivariance (BOTH local-frame hetero sub-beads AND coarse worker fitter!)
    R_t1_tr, t_t1_tr = compose_rigid(Q, u_large, R_t1, t_t1)
    I_het_1 = _compute_noisefree_hetero_curve(P, P_w, R_loc, R_w, R_t1, t_t1, Q_FULL)
    I_het_2 = _compute_noisefree_hetero_curve(P_tr, P_w[p_perm], R_loc_tr, R_w[r_perm], R_t1_tr, t_t1_tr, Q_FULL)
    het_max_diff = float(np.max(np.abs(I_het_1 - I_het_2)))
    I_crs_1 = debye_scattering(np.vstack([P, apply_pose(R_loc, R_t1, t_t1)]), np.concatenate([P_w, R_w]), Q_FULL, SIGMA_WORK_FF)
    I_crs_2 = debye_scattering(np.vstack([P_tr, apply_pose(R_loc_tr, R_t1_tr, t_t1_tr)]), np.concatenate([P_w[p_perm], R_w[r_perm]]), Q_FULL, SIGMA_WORK_FF)
    crs_max_diff = float(np.max(np.abs(I_crs_1 - I_crs_2)))

    g2_tr_res = invoke_blind_worker({
        "task": "gate0b2_scat", "P_coords": P_tr.tolist(), "P_weights": P_w[p_perm].tolist(),
        "R_local_coords": R_loc_tr.tolist(), "R_weights": R_w[r_perm].tolist(), "scale_L": SCALE_L,
        "candidates": cands_tr, "loc_restraints": rests_l1_tr[:2], "q_work": Q_WORK.tolist(),
        "I_work": I_full_a[:Q_WORK_N].tolist(), "cov_work": sim2["cov_work_obs"].tolist(),
        "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
    })["deterministic_result"]
    g2_orig_res = o2a["deterministic_result"]
    g2_status_same = (g2_orig_res["status"] == g2_tr_res["status"])
    g2_chi2_diff = abs(float(g2_orig_res["chi2_per_dof"]) - float(g2_tr_res["chi2_per_dof"]))
    g2_pose_ok = True
    if g2_orig_res["status"] == "UNIQUE_POSE":
        Rg2b, tg2b = invert_common_rigid(Q, u_large, np.asarray(g2_tr_res["R"]), np.asarray(g2_tr_res["t"]))
        g2_pose_ok = (
            cls_relabel_map[g2_orig_res["selected_class"]] == g2_tr_res["selected_class"]
            and float(np.linalg.norm(tg2b - np.asarray(g2_orig_res["t"]))) <= 1e-3
            and rot_angle_deg(Rg2b, np.asarray(g2_orig_res["R"])) <= 0.05
        )
    checks["equivariance_0b2_hetero_and_fitter"] = {
        "hetero_subbead_curve_max_diff": het_max_diff, "coarse_worker_curve_max_diff": crs_max_diff,
        "status_match": g2_status_same, "chi2_per_dof_diff": g2_chi2_diff, "pose_and_class_equiv": g2_pose_ok,
        "pass": het_max_diff <= 1e-11 and crs_max_diff <= 1e-11 and g2_status_same and g2_chi2_diff <= 1e-8 and g2_pose_ok,
    }

    # 8. Gate 0B-3 Probe/Candidate/Class Relabeling Equivariance on z=+/-4, x=+/-4 Symmetric Tie
    sym_pts = {"p0": np.array([0., 0., 4.]), "p1": np.array([0., 0., -4.]), "p2": np.array([4., 0., 0.]), "p3": np.array([-4., 0., 0.])}
    probe_z7, probe_x7 = np.array([0., 0., 7.]), np.array([7., 0., 0.])

    def _mk_sym_ivs(anchor: np.ndarray, key_map: Dict[str, str]) -> Dict[str, List[str]]:
        return {key_map[k]: [rat_to_str(max(Fraction(0), float_to_quantized_rat(float(np.linalg.norm(pt - anchor))) - B_WORK_0B3_RAT)), rat_to_str(float_to_quantized_rat(float(np.linalg.norm(pt - anchor))) + B_WORK_0B3_RAT)] for k, pt in sym_pts.items()}

    km_a = {"p0": "cand_00", "p1": "cand_01", "p2": "cand_02", "p3": "cand_03"}
    km_b = {"p0": "cand_03", "p1": "cand_02", "p2": "cand_01", "p3": "cand_00"}
    cm_a = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02", "cand_03": "EC_03"}
    cm_b = {"cand_03": "EC_09", "cand_02": "EC_08", "cand_01": "EC_07", "cand_00": "EC_06"}
    res_tie_a = invoke_blind_worker({"task": "gate0b3_commit", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in cm_a.items()], "catalog": [{"probe_id": "probe_00", "priority_rank": 0, "cand_intervals": _mk_sym_ivs(probe_z7, km_a)}, {"probe_id": "probe_01", "priority_rank": 1, "cand_intervals": _mk_sym_ivs(probe_x7, km_a)}]})["deterministic_result"]
    res_tie_b = invoke_blind_worker({"task": "gate0b3_commit", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in cm_b.items()], "catalog": [{"probe_id": "probe_00", "priority_rank": 1, "cand_intervals": _mk_sym_ivs(probe_x7, km_b)}, {"probe_id": "probe_01", "priority_rank": 0, "cand_intervals": _mk_sym_ivs(probe_z7, km_b)}]})["deterministic_result"]
    phys_a = "Z7" if res_tie_a["committed_probe_id"] == "probe_00" else "X7"
    phys_b = "X7" if res_tie_b["committed_probe_id"] == "probe_00" else "Z7"
    checks["equivariance_0b3_relabeling_and_symmetric_tie"] = {
        "commit_id_a": res_tie_a["committed_probe_id"], "commit_id_b": res_tie_b["committed_probe_id"],
        "physical_probe_a": phys_a, "physical_probe_b": phys_b, "pass": (phys_a == phys_b == "Z7"),
    }

    # 9. Zero-intervention continuation across all 5 worker tasks
    o1a_r, o1l2a_r, o2a_r, c3a_r, d3a_r = invoke_blind_worker(p1a), invoke_blind_worker(p1l2a), invoke_blind_worker(p2a), invoke_blind_worker(p3a), invoke_blind_worker(p3d)
    checks["zero_intervention_continuation"] = {
        "l1_match": o1a["det_result_sha256"] == o1a_r["det_result_sha256"],
        "l2_match": o1l2a["det_result_sha256"] == o1l2a_r["det_result_sha256"],
        "g2_match": o2a["det_result_sha256"] == o2a_r["det_result_sha256"],
        "g3_commit_match": c3a["det_result_sha256"] == c3a_r["det_result_sha256"],
        "g3_decode_match": d3a["det_result_sha256"] == d3a_r["det_result_sha256"],
    }
    checks["zero_intervention_continuation"]["pass"] = all(checks["zero_intervention_continuation"].values())

    # 10. Seccomp & cross-UID vault audit (explicitly distinguishing TESTED vs SKIPPED in operational metadata!)
    harness_seccomp = verify_seccomp_network_blocked()
    op_vault_audit: Dict[str, Any]
    if sealed_vault_sentinel is not None and os.geteuid() == 0:
        def _drop_probe() -> None:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)

        p_chk = subprocess.run([PROTENIX_PY, "-I", "-B", "-c", f"open({str(sealed_vault_sentinel)!r}, 'rb').read()"], preexec_fn=_drop_probe, close_fds=True, capture_output=True, text=True, timeout=20)
        eacces_ok = (p_chk.returncode != 0 and "PermissionError" in p_chk.stderr)
        if not eacces_ok:
            raise HardStopError("ERR_SEALED_VAULT_READABLE_BY_NOBODY", {"rc": p_chk.returncode, "stderr": p_chk.stderr[-400:]})
        op_vault_audit = {"vault_isolation_status": "TESTED_ROOT_VAULT_EACCES_PASS", "tested": True, "eacces_confirmed": True}
    else:
        op_vault_audit = {"vault_isolation_status": "SKIPPED_UNPRIVILEGED_NOBODY_REPLAY", "tested": False, "eacces_confirmed": None}

    checks["seccomp_and_worker_env_isolation"] = {
        "harness_seccomp_all_blocked_eperm": harness_seccomp["all_blocked_eperm"],
        "workers_all_seccomp_eperm": _WORKER_AUDIT.all_seccomp_ok,
        "workers_all_nobody_no_groups": _WORKER_AUDIT.all_nobody_ok,
        "workers_all_flags_single_thread": _WORKER_AUDIT.all_flags_ok,
        "pass": harness_seccomp["all_blocked_eperm"] and _WORKER_AUDIT.all_seccomp_ok and _WORKER_AUDIT.all_nobody_ok and _WORKER_AUDIT.all_flags_ok,
    }

    return {"checks": checks, "overall_pass": all(bool(v["pass"]) for v in checks.values())}, op_vault_audit


# ============================================================================
# Gate 0B-1: Sparse Interface Localization Alone (Layer 1 & Layer 2)
# ============================================================================

def _infeas_breakdown(statuses_and_kinds: List[Tuple[str, Optional[str]]]) -> Dict[str, int]:
    out = {"UNIQUE_POSE": 0, "AMBIGUOUS_MULTI_CLASS": 0, "REFUSED_PROVEN_CONTRADICTION": 0, "REFUSED_NO_SOLUTION_FOUND_OR_NO_COMPAT": 0, "UNIDENTIFIED": 0}
    for st, kind in statuses_and_kinds:
        if st == "UNIQUE_POSE":
            out["UNIQUE_POSE"] += 1
        elif st == "AMBIGUOUS_MULTI_CLASS":
            out["AMBIGUOUS_MULTI_CLASS"] += 1
        elif st == "UNIDENTIFIED":
            out["UNIDENTIFIED"] += 1
        elif st == "REFUSED_INFEASIBLE":
            if kind and kind.startswith("PROVEN_"):
                out["REFUSED_PROVEN_CONTRADICTION"] += 1
            else:
                out["REFUSED_NO_SOLUTION_FOUND_OR_NO_COMPAT"] += 1
    return out


def run_gate0b1(ns: str, *, partial_progress: Optional[Dict[str, Any]] = None, inject_midrun_fault: bool = False, _worker_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> Dict[str, Any]:
    # ---------------- LAYER 1 ----------------
    l1_tasks: Dict[str, Dict[str, Any]] = {}
    l1_hooks: Dict[str, Callable[[Dict[str, Any]], None]] = {}

    # 1a. Analytical zero-error (20/20)
    l1_ana_meta, l1_ana_events = [], []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_ana_v3", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        cands, t_idx, R_t, t_t, t_cls = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
        p_ids, r_ids = rng.choice(P.shape[0], size=6, replace=False), rng.choice(R_loc.shape[0], size=6, replace=False)
        rests = [{"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k]), "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k])}, P, R_loc, R_t, t_t), "tol": 1e-4 * SCALE_L} for k in range(6)]
        rests = [rests[int(o)] for o in rng.permutation(len(rests))]
        l1_ana_events.append({"attempt_idx": idx + 1, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
        tk = f"L1_ana_{idx:02d}"
        l1_tasks[tk] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
        l1_hooks[tk] = lambda r, _P=P, _R=R_loc, _rs=rests, _cs=cands, _tk=tk: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=_rs, candidates=_cs, context_tag=_tk)
        l1_ana_meta.append({"idx": idx, "tk": tk, "R_t": R_t, "t_t": t_t, "t_idx": t_idx})

    # 1b. Hetero identifiable positives (20)
    l1_het_meta, l1_het_events = [], []
    l1_het_rej: Dict[str, int] = {}
    l1_het_attempts = 0
    l1_het_cap_exhausted = False
    l1_het_perm_unident = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_het_v3", idx))
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_L1:
                l1_het_cap_exhausted = True
                break
            pa += 1
            l1_het_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            cands, t_idx, R_t, t_t, t_cls = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
            P_true = P + rng.uniform(-L1_HETERO_MARKER_NOISE, L1_HETERO_MARKER_NOISE, size=P.shape)
            R_true_loc = R_loc + rng.uniform(-L1_HETERO_MARKER_NOISE, L1_HETERO_MARKER_NOISE, size=R_loc.shape)
            p_perm, r_perm = rng.permutation(P.shape[0]), rng.permutation(R_loc.shape[0])
            rests = []
            for k in range(4):
                pi, rj = int(p_perm[k]), int(r_perm[k])
                v_true = evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_true, R_true_loc, R_t, t_t)
                rests.append({"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": max(0.01, v_true + float(rng.uniform(-L1_HETERO_MEAS_NOISE, L1_HETERO_MEAS_NOISE))), "tol": L1_HETERO_EXACT_TOL})
            pi4, rj4 = int(p_perm[4]), int(r_perm[4])
            rests.append({"kind": "dist_upper", "p_idx": pi4, "r_idx": rj4, "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": pi4, "r_idx": rj4}, P_true, R_true_loc, R_t, t_t) + L1_HETERO_UPPER_SLACK, "tol": 0.0})
            p_air, r_air = sorted(int(p_perm[k]) for k in (5, 6, 7)), sorted(int(r_perm[k]) for k in (5, 6, 7))
            rests.append({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air, "upper_bound": evaluate_restraint_value({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air}, P_true, R_true_loc, R_t, t_t) + L1_HETERO_PATCH_SLACK, "tol": 0.0})
            rests = [rests[int(o)] for o in rng.permutation(len(rests))]

            compat_cls = {c["equiv_class"] for c in cands if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in rests) <= FEAS_EPS}
            if t_cls not in compat_cls:
                l1_het_rej["TRUE_NOT_FEASIBLE"] = l1_het_rej.get("TRUE_NOT_FEASIBLE", 0) + 1
                l1_het_events.append({"attempt_idx": l1_het_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "TRUE_NOT_FEASIBLE"})
                continue
            if compat_cls != {t_cls}:
                l1_het_rej["MULTI_COMPAT_CLASSES"] = l1_het_rej.get("MULTI_COMPAT_CLASSES", 0) + 1
                l1_het_events.append({"attempt_idx": l1_het_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "MULTI_COMPAT_CLASSES"})
                continue

            l1_het_events.append({"attempt_idx": l1_het_attempts, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
            decoy_info = build_non_identity_decoy_restraints(rng, rests, P.shape[0], R_loc.shape[0])
            if not decoy_info["legal"]:
                l1_het_perm_unident += 1
            tk_s0, tk_loc, tk_perm = f"L1_het_{idx:02d}_S0", f"L1_het_{idx:02d}_LOC", f"L1_het_{idx:02d}_PERM"
            l1_tasks[tk_s0] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": None})
            l1_tasks[tk_loc] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
            l1_hooks[tk_s0] = lambda r, _P=P, _R=R_loc, _cs=cands, _tk=tk_s0: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=None, candidates=_cs, context_tag=_tk)
            l1_hooks[tk_loc] = lambda r, _P=P, _R=R_loc, _rs=rests, _cs=cands, _tk=tk_loc: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=_rs, candidates=_cs, context_tag=_tk)
            if decoy_info["legal"]:
                l1_tasks[tk_perm] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": decoy_info["decoy"]})
                l1_hooks[tk_perm] = lambda r, _P=P, _R=R_loc, _rs=decoy_info["decoy"], _cs=cands, _tk=tk_perm: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=_rs, candidates=_cs, context_tag=_tk)
            l1_het_meta.append({"idx": idx, "attempts": pa, "R_t": R_t, "t_t": t_t, "t_idx": t_idx, "decoy_info": decoy_info, "tk_s0": tk_s0, "tk_loc": tk_loc, "tk_perm": tk_perm if decoy_info["legal"] else None})
            built = True

    # 1c. Sub-book 1b weak/contaminated (20 x 3 = 60, randomized 12/60 mask)
    rng_q1b = np.random.default_rng(derive_seed(ns, "0b1", "L1_1b_quota_v3"))
    contam_slots_1b = set(int(x) for x in rng_q1b.choice(60, size=12, replace=False))
    l1_1b_meta, l1_1b_events = [], []
    c1b_att = c1b_wrong = c1b_aff = 0
    c1b_hist = {"0": 0, "1": 0, "2": 0, "3": 0}
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_1b_v3", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        cands, _, R_t, t_t, _ = gen_uniform_candidate_library_first(rng, 64, t_box=L1_DRAW_T_BOX)
        p_perm, r_perm = rng.permutation(P.shape[0]), rng.permutation(R_loc.shape[0])
        rests = []
        pa_c = pw = 0
        for k in range(3):
            pi, rj = int(p_perm[k]), int(r_perm[k])
            if (3 * idx + k) in contam_slots_1b:
                c1b_att += 1; pa_c += 1
                wp, wr = int(p_perm[(k + 5) % P.shape[0]]), int(r_perm[(k + 4) % R_loc.shape[0]])
                f_ub = float(rng.uniform(L1_1B_CONTAM_MIN, L1_1B_CONTAM_MAX))
                if evaluate_restraint_value({"kind": "dist_upper", "p_idx": wp, "r_idx": wr}, P, R_loc, R_t, t_t) > f_ub + FEAS_EPS:
                    c1b_wrong += 1; pw += 1
                rests.append({"kind": "dist_upper", "p_idx": wp, "r_idx": wr, "upper_bound": f_ub, "tol": 0.0})
            else:
                rests.append({"kind": "dist_upper", "p_idx": pi, "r_idx": rj, "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t) + L1_HETERO_PATCH_SLACK, "tol": 0.0})
        if pw > 0:
            c1b_aff += 1
        c1b_hist[str(pw)] = c1b_hist.get(str(pw), 0) + 1
        rests = [rests[int(o)] for o in rng.permutation(len(rests))]
        l1_1b_events.append({"attempt_idx": idx + 1, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
        tk = f"L1_1b_{idx:02d}"
        l1_tasks[tk] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
        l1_hooks[tk] = lambda r, _P=P, _R=R_loc, _rs=rests, _cs=cands, _tk=tk: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=_rs, candidates=_cs, context_tag=_tk)
        l1_1b_meta.append({"idx": idx, "tk": tk, "R_t": R_t, "t_t": t_t, "contam_attempts": pa_c, "realized_wrong": pw})

    # 1d. Uncovered library diagnostic (10)
    l1_unc_meta, l1_unc_events = [], []
    l1_unc_rej: Dict[str, int] = {}
    l1_unc_attempts = 0
    l1_unc_cap_exhausted = False
    for idx in range(10):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L1_uncov_v3", idx))
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_L1:
                l1_unc_cap_exhausted = True
                break
            pa += 1; l1_unc_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            R_t, t_t = random_so3(rng), rng.uniform(-L1_DRAW_T_BOX, L1_DRAW_T_BOX, size=3)
            cands, _ = gen_disjoint_candidate_library_with_forced(rng, 64, [], t_box=L1_DRAW_T_BOX, avoid_pose=(R_t, t_t))
            p_ids, r_ids = rng.choice(P.shape[0], size=6, replace=False), rng.choice(R_loc.shape[0], size=6, replace=False)
            rests = [{"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k]), "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": int(p_ids[k]), "r_idx": int(r_ids[k])}, P, R_loc, R_t, t_t), "tol": 0.05 * SCALE_L} for k in range(6)]
            if any(max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in rests) <= FEAS_EPS for c in cands):
                l1_unc_rej["ACCIDENTAL_LIBRARY_COMPAT"] = l1_unc_rej.get("ACCIDENTAL_LIBRARY_COMPAT", 0) + 1
                l1_unc_events.append({"attempt_idx": l1_unc_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "ACCIDENTAL_LIBRARY_COMPAT"})
                continue
            l1_unc_events.append({"attempt_idx": l1_unc_attempts, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
            tk = f"L1_unc_{idx:02d}"
            l1_tasks[tk] = _serialize_0b1_l1_blind({"P": P, "R_loc": R_loc, "candidates": cands, "restraints": rests})
            l1_hooks[tk] = lambda r, _P=P, _R=R_loc, _rs=rests, _cs=cands, _tk=tk: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=_rs, candidates=_cs, context_tag=_tk)
            l1_unc_meta.append({"idx": idx, "tk": tk, "attempts": pa})
            built = True

    # 1e. Layer 1 Counterexamples (7 explicit items; immediate HardStop on any false-unique!)
    rng_ce = np.random.default_rng(derive_seed(ns, "0b1", "L1_ce_v3"))
    P_ce, R_ce = gen_nondegenerate_phantom(rng_ce)
    cands_ce, _, _, _, _ = gen_uniform_candidate_library_first(rng_ce, 64, t_box=L1_DRAW_T_BOX)
    P_ax = np.array([[0.0, 0.0, -0.5 * SCALE_L], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5 * SCALE_L]], dtype=np.float64)
    R_ax1, R_ax2, t_ax = np.eye(3, dtype=np.float64), axis_angle_to_so3([0.0, 0.0, 1.0], math.pi / 2.0), np.array([0.0, 0.0, 0.3 * SCALE_L])
    cands_ax, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(R_ax1, t_ax, "ax1"), (R_ax2, t_ax, "ax2")], t_box=L1_DRAW_T_BOX)
    rests_ax = [{"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P_ax, R_ce, R_ax1, t_ax), "tol": 1e-4 * SCALE_L} for k in range(3)]
    c2_fix = build_physical_c2_symmetry_fixture(L=SCALE_L)
    cands_3a, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(c2_fix["R_id"], c2_fix["t_dup"], "sym_same"), (c2_fix["R_c2"], c2_fix["t_dup"], "sym_same")], t_box=L1_DRAW_T_BOX, sym_ops=c2_fix["sym_ops_c2"])
    cands_3b, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(c2_fix["R_id"], c2_fix["t_dup"], "dup_A"), (c2_fix["R_c2"], c2_fix["t_dup"], "dup_B")], t_box=L1_DRAW_T_BOX)
    oxy = build_coplanar_oxy_counterexample(h=0.4 * SCALE_L, L=SCALE_L)
    cands_oxy, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(oxy["R_pos"], oxy["t_pos"], "oxy_pos"), (oxy["R_neg"], oxy["t_neg"], "oxy_neg")], t_box=L1_DRAW_T_BOX)

    l1_ce_defs = [
        ("L1_ce1_slack", P_ce, R_ce, cands_ce, [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}], True),
        ("L1_ce2_axial", P_ax, R_ce, cands_ax, rests_ax, True),
        ("L1_ce3a_sym_c2", c2_fix["P"], c2_fix["R_local"], cands_3a, c2_fix["restraints"], False),
        ("L1_ce3b_dup_2cls", c2_fix["P"], c2_fix["R_local"], cands_3b, c2_fix["restraints"], True),
        ("L1_ce4_empty", P_ce, R_ce, cands_ce, [], True),
        ("L1_ce5_infeas", P_ce, R_ce, cands_ce, [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.05}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 9.0, "tol": 0.05}], True),
        ("L1_ce6_oxy", oxy["P"], oxy["R_local"], cands_oxy, oxy["restraints"], True),
    ]
    for tk, Pc, Rc, cc, rsc, forbid_u in l1_ce_defs:
        l1_tasks[tk] = _serialize_0b1_l1_blind({"P": Pc, "R_loc": Rc, "candidates": cc, "restraints": rsc})
        l1_hooks[tk] = lambda r, _P=Pc, _R=Rc, _rs=rsc, _cs=cc, _fu=forbid_u, _tk=tk: verify_full_0b1_output(r, layer=1, P=_P, R_local=_R, restraints=_rs, candidates=_cs, forbid_unique_hard_stop=_fu, context_tag=_tk)

    l1_res = _run_shuffled_isolated_tasks_with_immediate_verify(np.random.default_rng(derive_seed(ns, "0b1", "L1_shuffle_v3")), l1_tasks, l1_hooks, _worker_fn=_worker_fn)

    l1_ana_records = []
    for m in l1_ana_meta:
        ro = l1_res[m["tk"]]
        sc = _score_verified_pose(ro["deterministic_result"], m["R_t"], m["t_t"])
        l1_ana_records.append({"idx": m["idx"], "true_idx": m["t_idx"], "status": ro["deterministic_result"]["status"], "hit": sc["hit"], "budget": ro["deterministic_result"]["budget"], "input_sha256": ro["input_sha256"], "output_sha256": ro["det_result_sha256"], "trajectory_digest": ro["deterministic_result"]["trajectory_digest"]})
    l1_ana_hits = sum(r["hit"] for r in l1_ana_records)

    l1_het_records, l1_s0_vec, l1_loc_vec, l1_perm_vec, l1_perm_st_kinds = [], [], [], [], []
    for m in l1_het_meta:
        rs0, rloc = l1_res[m["tk_s0"]], l1_res[m["tk_loc"]]
        sc_s0, sc_loc = _score_verified_pose(rs0["deterministic_result"], m["R_t"], m["t_t"]), _score_verified_pose(rloc["deterministic_result"], m["R_t"], m["t_t"])
        if m["tk_perm"] is not None:
            rperm = l1_res[m["tk_perm"]]
            sc_perm = _score_verified_pose(rperm["deterministic_result"], m["R_t"], m["t_t"])
            perm_entry = {
                "legal": True, "six_props_matched": True, "status": rperm["deterministic_result"]["status"],
                "infeasibility_kind": rperm["deterministic_result"].get("infeasibility_kind"), "hit": sc_perm["hit"],
                "budget": rperm["deterministic_result"]["budget"], "input_sha256": rperm["input_sha256"],
                "output_sha256": rperm["det_result_sha256"], "trajectory_digest": rperm["deterministic_result"]["trajectory_digest"],
            }
            l1_perm_vec.append(sc_perm["hit"])
            l1_perm_st_kinds.append((perm_entry["status"], perm_entry["infeasibility_kind"]))
        else:
            perm_entry = {"legal": False, "six_props_matched": False, "status": "UNIDENTIFIED", "infeasibility_kind": None, "hit": None, "budget": None, "input_sha256": None, "output_sha256": None, "trajectory_digest": None}
            l1_perm_vec.append(None)
            l1_perm_st_kinds.append(("UNIDENTIFIED", None))
        l1_s0_vec.append(sc_s0["hit"]); l1_loc_vec.append(sc_loc["hit"])
        l1_het_records.append({
            "idx": m["idx"], "attempts": m["attempts"], "true_idx": m["t_idx"],
            "S0": {"status": rs0["deterministic_result"]["status"], "hit": sc_s0["hit"], "budget": rs0["deterministic_result"]["budget"], "input_sha256": rs0["input_sha256"], "output_sha256": rs0["det_result_sha256"], "trajectory_digest": rs0["deterministic_result"]["trajectory_digest"]},
            "S_loc": {"status": rloc["deterministic_result"]["status"], "hit": sc_loc["hit"], "t_err": sc_loc["t_err"], "rot_err_deg": sc_loc["rot_err_deg"], "budget": rloc["deterministic_result"]["budget"], "input_sha256": rloc["input_sha256"], "output_sha256": rloc["det_result_sha256"], "trajectory_digest": rloc["deterministic_result"]["trajectory_digest"]},
            "S_perm": perm_entry,
        })
    h_l1_s0, h_l1_loc = sum(l1_s0_vec), sum(l1_loc_vec)
    h_l1_perm = sum(x for x in l1_perm_vec if x is not None)
    l1_pair_s0, l1_pair_perm = _paired_comparison_stats(l1_loc_vec, l1_s0_vec), _paired_comparison_stats(l1_loc_vec, l1_perm_vec)

    l1_1b_records = [
        {"idx": m["idx"], "contam_attempts": m["contam_attempts"], "realized_wrong": m["realized_wrong"], "status": l1_res[m["tk"]]["deterministic_result"]["status"], "hit": _score_verified_pose(l1_res[m["tk"]]["deterministic_result"], m["R_t"], m["t_t"])["hit"], "budget": l1_res[m["tk"]]["deterministic_result"]["budget"], "trajectory_digest": l1_res[m["tk"]]["deterministic_result"]["trajectory_digest"]}
        for m in l1_1b_meta
    ]
    l1_unc_records = [
        {
            "idx": m["idx"], "attempts": m["attempts"], "verified_zero_compat_library_classes": True,
            "status": l1_res[m["tk"]]["deterministic_result"]["status"],
            "budget": l1_res[m["tk"]]["deterministic_result"]["budget"],
            "input_sha256": l1_res[m["tk"]]["input_sha256"],
            "output_sha256": l1_res[m["tk"]]["det_result_sha256"],
            "trajectory_digest": l1_res[m["tk"]]["deterministic_result"]["trajectory_digest"],
        }
        for m in l1_unc_meta
    ]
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
    l1_pass = (not l1_het_cap_exhausted) and (len(l1_het_records) == 20) and (l1_ana_hits == 20) and (h_l1_loc >= 16) and (l1_pair_s0["net"] is not None and l1_pair_s0["net"] >= 4) and (l1_pair_perm["net"] is not None and l1_pair_perm["net"] >= 4) and (l1_het_perm_unident == 0) and l1_unc_pass and l1_ce_pass

    layer1_dict = {
        "analytical_pos_ctrl": {
            "n_planned": 20, "n_accepted": len(l1_ana_records), "effective_denominator": 20,
            "generation_log": {"attempted": 20, "accepted": 20, "rejected_total": 0, "rejection_reasons": {}, "max_attempts_per_problem": 1, "cap_exhausted": False, "attempt_events": l1_ana_events},
            "hits": l1_ana_hits, "pass": l1_ana_hits == 20, "problems": l1_ana_records,
        },
        "hetero_identifiable": {
            "n_planned": 20, "n_accepted": len(l1_het_records), "effective_denominator": 20,
            "generation_log": {"attempted": l1_het_attempts, "accepted": len(l1_het_records), "rejected_total": l1_het_attempts - len(l1_het_records), "rejection_reasons": l1_het_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_L1, "cap_exhausted": l1_het_cap_exhausted, "attempt_events": l1_het_events},
            "any_in_pool_coverage_by_construction": 20,
            "S0_hits": h_l1_s0, "S_loc_hits": h_l1_loc, "S_perm_hits": h_l1_perm,
            "S_perm_status_breakdown": _infeas_breakdown(l1_perm_st_kinds),
            "paired_S_loc_vs_S0": l1_pair_s0, "paired_S_loc_vs_S_perm": l1_pair_perm,
            "perm_unidentified_count": l1_het_perm_unident, "problems": l1_het_records,
        },
        "subbook_1b_weak_noisy": {
            "n_planned": 20, "n_accepted": len(l1_1b_records), "effective_denominator": 20,
            "generation_log": {"attempted": 20, "accepted": 20, "rejected_total": 0, "rejection_reasons": {}, "max_attempts_per_problem": 1, "cap_exhausted": False, "attempt_events": l1_1b_events},
            "total_restraints": 60, "contamination_quota": 12, "contamination_attempts": c1b_att,
            "realized_wrong_restraints": c1b_wrong, "affected_problems": c1b_aff, "wrong_per_problem_hist": c1b_hist,
            "n_unique_correct": sum(r["hit"] for r in l1_1b_records),
            "n_unique_wrong": sum(1 for r in l1_1b_records if r["status"] == "UNIQUE_POSE" and r["hit"] == 0),
            "n_refused_infeasible": sum(1 for r in l1_1b_records if r["status"] == "REFUSED_INFEASIBLE"),
            "n_ambiguous": sum(1 for r in l1_1b_records if r["status"] == "AMBIGUOUS_MULTI_CLASS"),
            "problems": l1_1b_records,
        },
        "uncovered_library_diag": {
            "n_planned": 10, "n_accepted": len(l1_unc_records), "effective_denominator": 10,
            "generation_log": {"attempted": l1_unc_attempts, "accepted": len(l1_unc_records), "rejected_total": l1_unc_attempts - len(l1_unc_records), "rejection_reasons": l1_unc_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_L1, "cap_exhausted": l1_unc_cap_exhausted, "attempt_events": l1_unc_events},
            "any_in_pool_coverage": 0, "n_refused_infeasible": l1_unc_refused,
            "n_false_unique": sum(1 for r in l1_unc_records if r["status"] == "UNIQUE_POSE"),
            "pass": l1_unc_pass, "problems": l1_unc_records,
        },
        "counterexamples": {"cases": ce_l1, "pass": l1_ce_pass},
        "layer1_pass": l1_pass,
    }
    if partial_progress is not None:
        partial_progress["gate_0b1_partial"] = {"layer1": layer1_dict, "layer2": None}
    if inject_midrun_fault:
        raise HardStopError("ERR_INJECTED_MIDRUN_FAULT_AFTER_0B1_LAYER1", {"completed_subbook": "gate_0b1.layer1"})

    # ---------------- LAYER 2 ----------------
    l2_tasks: Dict[str, Dict[str, Any]] = {}
    l2_hooks: Dict[str, Callable[[Dict[str, Any]], None]] = {}

    # 2a. Analytical 4x3 (20/20)
    l2_2a_meta, l2_2a_events = [], []
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_2a_v3", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-L2_2A_DRAW_T_BOX, L2_2A_DRAW_T_BOX, size=3)
        p_ids, r_ids = list(rng.choice(P.shape[0], size=4, replace=False)), list(rng.choice(R_loc.shape[0], size=3, replace=False))
        for _ in range(50):
            s_m = np.linalg.svd(2.0 * (P[p_ids[1:]] - P[p_ids[0:1]]), compute_uv=False)
            R3 = R_loc[r_ids]
            s_u = np.linalg.svd((R3 - np.mean(R3, axis=0)[None, :]).T, compute_uv=False)
            if len(s_m) == 3 and float(s_m[2]) > 0.3 * SCALE_L and len(s_u) >= 2 and float(s_u[1]) > 0.2 * SCALE_L:
                break
            p_ids, r_ids = list(rng.choice(P.shape[0], size=4, replace=False)), list(rng.choice(R_loc.shape[0], size=3, replace=False))
        rests = [{"kind": "dist_exact", "p_idx": int(pi), "r_idx": int(rj), "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": int(pi), "r_idx": int(rj)}, P, R_loc, R_t, t_t), "tol": 1e-4 * SCALE_L} for pi in p_ids for rj in r_ids]
        rests = [rests[int(o)] for o in rng.permutation(len(rests))]
        l2_2a_events.append({"attempt_idx": idx + 1, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
        tk = f"L2_2a_{idx:02d}"
        l2_tasks[tk] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests, "domain_radius": OMEGA_L2_RADIUS})
        l2_hooks[tk] = lambda r, _P=P, _R=R_loc, _rs=rests, _tk=tk: verify_full_0b1_output(r, layer=2, P=_P, R_local=_R, restraints=_rs, omega_radius=OMEGA_L2_RADIUS, context_tag=_tk)
        l2_2a_meta.append({"idx": idx, "tk": tk, "R_t": R_t, "t_t": t_t})

    # 2-main. Hetero continuous identifiable (20)
    delta_m_l2, eta_m_l2 = L2_MAIN_MARKER_NOISE, L2_MAIN_MEAS_NOISE
    delta_max_l2 = 2.0 * math.sqrt(3.0) * delta_m_l2 + eta_m_l2
    tol_l2 = L2_MAIN_EXACT_TOL
    eps_tot_l2 = tol_l2 + FEAS_EPS + delta_max_l2
    l2_m_meta, l2_m_events = [], []
    l2_m_rej: Dict[str, int] = {}
    l2_m_attempts = 0
    l2_m_cap_exhausted = False
    l2_m_perm_unident = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_main_v3", idx))
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_L2:
                l2_m_cap_exhausted = True
                break
            pa += 1; l2_m_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng)
            best_p, best_sm = None, -1.0
            for comb in itertools.combinations(range(P.shape[0]), 4):
                s_m = np.linalg.svd(2.0 * (P[list(comb)][1:] - P[list(comb)][0:1]), compute_uv=False)
                if len(s_m) == 3 and float(s_m[2]) > best_sm:
                    best_sm, best_p = float(s_m[2]), list(comb)
            best_r, best_s2 = None, -1.0
            for comb in itertools.combinations(range(R_loc.shape[0]), 3):
                R3 = R_loc[list(comb)]
                s_u = np.linalg.svd((R3 - np.mean(R3, axis=0)[None, :]).T, compute_uv=False)
                if len(s_u) >= 2 and float(s_u[1]) > best_s2:
                    best_s2, best_r = float(s_u[1]), list(comb)
            if best_p is None or best_r is None or best_sm < L2_SIMPLEX_MIN_SM or best_s2 < L2_SIMPLEX_MIN_S2:
                l2_m_rej["LOW_SIMPLEX_CONDITIONING"] = l2_m_rej.get("LOW_SIMPLEX_CONDITIONING", 0) + 1
                l2_m_events.append({"attempt_idx": l2_m_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "LOW_SIMPLEX_CONDITIONING"})
                continue

            R_t, t_t = random_so3(rng), rng.uniform(-L2_MAIN_DRAW_T_BOX, L2_MAIN_DRAW_T_BOX, size=3)
            cr = np.mean(R_loc[best_r], axis=0)
            rho_max = 0.0
            for rj in best_r:
                ds = [evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t) for pi in best_p]
                betas = [eps_tot_l2 * (2.0 * d + eps_tot_l2) for d in ds]
                rho_max = max(rho_max, float(np.linalg.norm([betas[i] + betas[0] for i in range(1, 4)])) / best_sm)
            sin_half = min(1.0, math.sqrt(3.0) * rho_max / (2.0 * best_s2))
            theta_bound_deg = 2.0 * math.degrees(math.asin(sin_half))
            t_bound_err = rho_max + 2.0 * sin_half * float(np.linalg.norm(cr))
            if not (theta_bound_deg < 14.5 and t_bound_err < 0.95):
                l2_m_rej["CERT_BOUND_EXCEEDED"] = l2_m_rej.get("CERT_BOUND_EXCEEDED", 0) + 1
                l2_m_events.append({"attempt_idx": l2_m_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "CERT_BOUND_EXCEEDED"})
                continue

            P_true = P + rng.uniform(-delta_m_l2, delta_m_l2, size=P.shape)
            R_true_loc = R_loc + rng.uniform(-delta_m_l2, delta_m_l2, size=R_loc.shape)
            rests = [{"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": max(0.01, evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_true, R_true_loc, R_t, t_t) + float(rng.uniform(-eta_m_l2, eta_m_l2))), "tol": tol_l2} for pi in best_p for rj in best_r]
            rests = [rests[int(o)] for o in rng.permutation(len(rests))]
            if max(restraint_violation(r, P, R_loc, R_t, t_t) for r in rests) > FEAS_EPS:
                l2_m_rej["TRUE_NOT_FEASIBLE"] = l2_m_rej.get("TRUE_NOT_FEASIBLE", 0) + 1
                l2_m_events.append({"attempt_idx": l2_m_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "TRUE_NOT_FEASIBLE"})
                continue

            l2_m_events.append({"attempt_idx": l2_m_attempts, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
            decoy_info = build_non_identity_decoy_restraints(rng, rests, P.shape[0], R_loc.shape[0])
            if not decoy_info["legal"]:
                l2_m_perm_unident += 1
            tk_s0, tk_loc, tk_perm = f"L2_main_{idx:02d}_S0", f"L2_main_{idx:02d}_LOC", f"L2_main_{idx:02d}_PERM"
            l2_tasks[tk_s0] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": None, "domain_radius": OMEGA_L2_RADIUS})
            l2_tasks[tk_loc] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests, "domain_radius": OMEGA_L2_RADIUS})
            l2_hooks[tk_s0] = lambda r, _P=P, _R=R_loc, _tk=tk_s0: verify_full_0b1_output(r, layer=2, P=_P, R_local=_R, restraints=None, omega_radius=OMEGA_L2_RADIUS, context_tag=_tk)
            l2_hooks[tk_loc] = lambda r, _P=P, _R=R_loc, _rs=rests, _tk=tk_loc: verify_full_0b1_output(r, layer=2, P=_P, R_local=_R, restraints=_rs, omega_radius=OMEGA_L2_RADIUS, context_tag=_tk)
            if decoy_info["legal"]:
                l2_tasks[tk_perm] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": decoy_info["decoy"], "domain_radius": OMEGA_L2_RADIUS})
                l2_hooks[tk_perm] = lambda r, _P=P, _R=R_loc, _rs=decoy_info["decoy"], _tk=tk_perm: verify_full_0b1_output(r, layer=2, P=_P, R_local=_R, restraints=_rs, omega_radius=OMEGA_L2_RADIUS, context_tag=_tk)
            l2_m_meta.append({"idx": idx, "attempts": pa, "R_t": R_t, "t_t": t_t, "theta_bound_deg": round(theta_bound_deg, 6), "t_bound_err": round(t_bound_err, 6), "decoy_info": decoy_info, "tk_s0": tk_s0, "tk_loc": tk_loc, "tk_perm": tk_perm if decoy_info["legal"] else None})
            built = True

    # 2b. Exploratory realistic weak + noisy + contaminated continuous book (20 problems x 3 = 60, 12/60 quota, +/-0.015L noise!)
    rng_q2b = np.random.default_rng(derive_seed(ns, "0b1", "L2_2b_quota_v3"))
    contam_slots_2b = set(int(x) for x in rng_q2b.choice(60, size=12, replace=False))
    l2_2b_meta, l2_2b_events = [], []
    c2b_att = c2b_wrong = c2b_aff = 0
    c2b_hist = {"0": 0, "1": 0, "2": 0, "3": 0}
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b1", "L2_2b_v3", idx))
        P, R_loc = gen_nondegenerate_phantom(rng)
        R_t, t_t = random_so3(rng), rng.uniform(-L2_MAIN_DRAW_T_BOX, L2_MAIN_DRAW_T_BOX, size=3)
        P_true = P + rng.uniform(-L2_2B_MARKER_NOISE, L2_2B_MARKER_NOISE, size=P.shape)
        R_true_loc = R_loc + rng.uniform(-L2_2B_MARKER_NOISE, L2_2B_MARKER_NOISE, size=R_loc.shape)
        p_perm, r_perm = rng.permutation(P.shape[0]), rng.permutation(R_loc.shape[0])
        rests = []
        pa_c = pw = 0
        for k in range(3):
            is_contam = (3 * idx + k) in contam_slots_2b
            if k < 2:
                if is_contam:
                    c2b_att += 1; pa_c += 1
                    wp, wr = int(p_perm[(k + 5) % P.shape[0]]), int(r_perm[(k + 4) % R_loc.shape[0]])
                    f_ub = float(rng.uniform(L2_2B_CONTAM_UPPER_MIN, L2_2B_CONTAM_UPPER_MAX))
                    if evaluate_restraint_value({"kind": "dist_upper", "p_idx": wp, "r_idx": wr}, P, R_loc, R_t, t_t) > f_ub + FEAS_EPS:
                        c2b_wrong += 1; pw += 1
                    rests.append({"kind": "dist_upper", "p_idx": wp, "r_idx": wr, "upper_bound": f_ub, "tol": 0.0})
                else:
                    pi, rj = int(p_perm[k]), int(r_perm[k])
                    rests.append({"kind": "dist_upper", "p_idx": pi, "r_idx": rj, "upper_bound": evaluate_restraint_value({"kind": "dist_upper", "p_idx": pi, "r_idx": rj}, P_true, R_true_loc, R_t, t_t) + L2_2B_UPPER_SLACK, "tol": 0.0})
            else:
                if is_contam:
                    c2b_att += 1; pa_c += 1
                    p_air = sorted(int(p_perm[j]) for j in (6, 7, 8))
                    r_air = sorted(int(r_perm[j]) for j in (6, 7, 8))
                    f_ub = float(rng.uniform(L2_2B_CONTAM_PATCH_MIN, L2_2B_CONTAM_PATCH_MAX))
                    if evaluate_restraint_value({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air}, P, R_loc, R_t, t_t) > f_ub + FEAS_EPS:
                        c2b_wrong += 1; pw += 1
                    rests.append({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air, "upper_bound": f_ub, "tol": 0.0})
                else:
                    p_air = sorted(int(p_perm[j]) for j in (2, 3, 4))
                    r_air = sorted(int(r_perm[j]) for j in (2, 3, 4))
                    rests.append({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air, "upper_bound": evaluate_restraint_value({"kind": "air_patch", "p_indices": p_air, "r_indices": r_air}, P_true, R_true_loc, R_t, t_t) + L2_2B_PATCH_SLACK, "tol": 0.0})
        if pw > 0:
            c2b_aff += 1
        c2b_hist[str(pw)] = c2b_hist.get(str(pw), 0) + 1
        rests = [rests[int(o)] for o in rng.permutation(len(rests))]
        l2_2b_events.append({"attempt_idx": idx + 1, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
        tk = f"L2_2b_{idx:02d}"
        l2_tasks[tk] = _serialize_0b1_l2_blind({"P": P, "R_loc": R_loc, "restraints": rests, "domain_radius": OMEGA_L2_RADIUS})
        l2_hooks[tk] = lambda r, _P=P, _R=R_loc, _rs=rests, _tk=tk: verify_full_0b1_output(r, layer=2, P=_P, R_local=_R, restraints=_rs, omega_radius=OMEGA_L2_RADIUS, context_tag=_tk)
        l2_2b_meta.append({"idx": idx, "tk": tk, "R_t": R_t, "t_t": t_t, "contam_attempts": pa_c, "realized_wrong": pw})

    # 2e. Layer 2 Counterexamples (8 explicit items; immediate verify on EVERY mode + immediate hard stop on false-unique!)
    P_mir = np.array([[0.0, 0.0, 0.0], [SCALE_L, 0.0, 0.0], [0.0, SCALE_L, 0.0]], dtype=np.float64)
    R_mir = np.array([[0.0, 0.0, 0.0], [0.4 * SCALE_L, 0.0, 0.0], [0.0, 0.4 * SCALE_L, 0.0]], dtype=np.float64)
    t_mir_pos, t_mir_neg = np.array([0.2 * SCALE_L, 0.2 * SCALE_L, 0.4 * SCALE_L]), np.array([0.2 * SCALE_L, 0.2 * SCALE_L, -0.4 * SCALE_L])
    rests_mir = [{"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P_mir, R_mir, np.eye(3), t_mir_pos), "tol": 1e-4 * SCALE_L} for pi in range(3) for rj in range(3)]

    l2_ce_defs = [
        ("L2_ce1_slack", P_ce, R_ce, None, [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}], True),
        ("L2_ce2_axial", P_ax, R_ce, None, rests_ax, True),
        ("L2_ce3a_sym_c2", c2_fix["P"], c2_fix["R_local"], c2_fix["sym_ops_c2"], c2_fix["restraints"], False),
        ("L2_ce3b_dup_2cls", c2_fix["P"], c2_fix["R_local"], [{"name": "identity"}], c2_fix["restraints"], True),
        ("L2_ce4_empty", P_ce, R_ce, None, [], True),
        ("L2_ce5_infeas_contradict", P_ce, R_ce, None, [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.000, "tol": 0.001}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.003, "tol": 0.001}], True),
        ("L2_ce6a_oxy_6dist", oxy["P"], oxy["R_local"], None, oxy["restraints"], True),
        ("L2_ce6b_coplanar_3pt_mirror", P_mir, R_mir, None, rests_mir, True),
    ]
    for tk, Pc, Rc, sops, rsc, forbid_u in l2_ce_defs:
        l2_tasks[tk] = _serialize_0b1_l2_blind({"P": Pc, "R_loc": Rc, "sym_ops": sops, "restraints": rsc, "domain_radius": OMEGA_L2_RADIUS})
        l2_hooks[tk] = lambda r, _P=Pc, _R=Rc, _rs=rsc, _s=sops, _fu=forbid_u, _tk=tk: verify_full_0b1_output(r, layer=2, P=_P, R_local=_R, restraints=_rs, sym_ops=_s, omega_radius=OMEGA_L2_RADIUS, forbid_unique_hard_stop=_fu, context_tag=_tk)

    l2_res = _run_shuffled_isolated_tasks_with_immediate_verify(np.random.default_rng(derive_seed(ns, "0b1", "L2_shuffle_v3")), l2_tasks, l2_hooks, _worker_fn=_worker_fn)

    l2_2a_records = []
    for m in l2_2a_meta:
        ro = l2_res[m["tk"]]
        sc = _score_verified_pose(ro["deterministic_result"], m["R_t"], m["t_t"])
        l2_2a_records.append({"idx": m["idx"], "status": ro["deterministic_result"]["status"], "hit": sc["hit"], "max_viol": ro["deterministic_result"].get("max_viol"), "budget": ro["deterministic_result"]["budget"], "input_sha256": ro["input_sha256"], "output_sha256": ro["det_result_sha256"], "trajectory_digest": ro["deterministic_result"]["trajectory_digest"]})
    h_l2_2a = sum(r["hit"] for r in l2_2a_records)

    l2_m_records, l2_s0_vec, l2_loc_vec, l2_perm_vec, l2_perm_st_kinds = [], [], [], [], []
    cov_s0 = cov_loc = cov_perm = 0
    for m in l2_m_meta:
        rs0, rloc = l2_res[m["tk_s0"]], l2_res[m["tk_loc"]]
        sc_s0, sc_loc = _score_verified_pose(rs0["deterministic_result"], m["R_t"], m["t_t"]), _score_verified_pose(rloc["deterministic_result"], m["R_t"], m["t_t"])
        c_s0 = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), m["R_t"], m["t_t"], tol_t=POS_TOL_T, tol_deg=POS_TOL_DEG)["matched"] for md in (rs0["deterministic_result"].get("proposed_modes") or []))
        c_loc = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), m["R_t"], m["t_t"], tol_t=POS_TOL_T, tol_deg=POS_TOL_DEG)["matched"] for md in (rloc["deterministic_result"].get("proposed_modes") or []))
        if sc_s0["hit"] > int(c_s0) or sc_loc["hit"] > int(c_loc):
            raise HardStopError("ERR_0B1_L2_HIT_EXCEEDS_COVERED", {"idx": m["idx"], "s0": (sc_s0["hit"], c_s0), "loc": (sc_loc["hit"], c_loc)})
        if c_s0: cov_s0 += 1
        if c_loc: cov_loc += 1
        if m["tk_perm"] is not None:
            rperm = l2_res[m["tk_perm"]]
            sc_perm = _score_verified_pose(rperm["deterministic_result"], m["R_t"], m["t_t"])
            c_perm = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), m["R_t"], m["t_t"], tol_t=POS_TOL_T, tol_deg=POS_TOL_DEG)["matched"] for md in (rperm["deterministic_result"].get("proposed_modes") or []))
            if sc_perm["hit"] > int(c_perm):
                raise HardStopError("ERR_0B1_L2_HIT_EXCEEDS_COVERED", {"idx": m["idx"], "perm": (sc_perm["hit"], c_perm)})
            if c_perm: cov_perm += 1
            perm_entry = {
                "legal": True, "six_props_matched": True, "status": rperm["deterministic_result"]["status"],
                "infeasibility_kind": rperm["deterministic_result"].get("infeasibility_kind"), "hit": sc_perm["hit"],
                "proposal_covered": c_perm, "n_clusters": rperm["deterministic_result"]["n_clusters"],
                "budget": rperm["deterministic_result"]["budget"], "input_sha256": rperm["input_sha256"],
                "output_sha256": rperm["det_result_sha256"], "trajectory_digest": rperm["deterministic_result"]["trajectory_digest"],
            }
            l2_perm_vec.append(sc_perm["hit"])
            l2_perm_st_kinds.append((perm_entry["status"], perm_entry["infeasibility_kind"]))
        else:
            perm_entry = {"legal": False, "six_props_matched": False, "status": "UNIDENTIFIED", "infeasibility_kind": None, "hit": None, "proposal_covered": None, "n_clusters": None, "budget": None, "input_sha256": None, "output_sha256": None, "trajectory_digest": None}
            l2_perm_vec.append(None)
            l2_perm_st_kinds.append(("UNIDENTIFIED", None))
        l2_s0_vec.append(sc_s0["hit"]); l2_loc_vec.append(sc_loc["hit"])
        l2_m_records.append({
            "idx": m["idx"], "attempts": m["attempts"], "cert_theta_deg": m["theta_bound_deg"], "cert_t_err": m["t_bound_err"],
            "S0": {"status": rs0["deterministic_result"]["status"], "hit": sc_s0["hit"], "proposal_covered": c_s0, "n_clusters": rs0["deterministic_result"]["n_clusters"], "budget": rs0["deterministic_result"]["budget"], "input_sha256": rs0["input_sha256"], "output_sha256": rs0["det_result_sha256"], "trajectory_digest": rs0["deterministic_result"]["trajectory_digest"]},
            "S_loc": {"status": rloc["deterministic_result"]["status"], "hit": sc_loc["hit"], "proposal_covered": c_loc, "n_clusters": rloc["deterministic_result"]["n_clusters"], "max_viol": rloc["deterministic_result"].get("max_viol"), "t_err": sc_loc["t_err"], "rot_err_deg": sc_loc["rot_err_deg"], "budget": rloc["deterministic_result"]["budget"], "input_sha256": rloc["input_sha256"], "output_sha256": rloc["det_result_sha256"], "trajectory_digest": rloc["deterministic_result"]["trajectory_digest"]},
            "S_perm": perm_entry,
        })
    h_l2_s0, h_l2_loc = sum(l2_s0_vec), sum(l2_loc_vec)
    h_l2_perm = sum(x for x in l2_perm_vec if x is not None)
    l2_pair_s0, l2_pair_perm = _paired_comparison_stats(l2_loc_vec, l2_s0_vec), _paired_comparison_stats(l2_loc_vec, l2_perm_vec)

    l2_2b_records = [
        {"idx": m["idx"], "contam_attempts": m["contam_attempts"], "realized_wrong": m["realized_wrong"], "status": l2_res[m["tk"]]["deterministic_result"]["status"], "infeasibility_kind": l2_res[m["tk"]]["deterministic_result"].get("infeasibility_kind"), "hit": _score_verified_pose(l2_res[m["tk"]]["deterministic_result"], m["R_t"], m["t_t"])["hit"], "n_clusters": l2_res[m["tk"]]["deterministic_result"]["n_clusters"], "budget": l2_res[m["tk"]]["deterministic_result"]["budget"], "trajectory_digest": l2_res[m["tk"]]["deterministic_result"]["trajectory_digest"]}
        for m in l2_2b_meta
    ]

    ce_oxy = l2_res["L2_ce6a_oxy_6dist"]["deterministic_result"]
    oxy_both = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), oxy["R_pos"], oxy["t_pos"])["matched"] for md in ce_oxy["proposed_modes"]) and any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), oxy["R_neg"], oxy["t_neg"])["matched"] for md in ce_oxy["proposed_modes"])
    ce_mir = l2_res["L2_ce6b_coplanar_3pt_mirror"]["deterministic_result"]
    mir_both = any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), np.eye(3), t_mir_pos)["matched"] for md in ce_mir["proposed_modes"]) and any(same_transform_pose_match(np.asarray(md["R"]), np.asarray(md["t"]), np.eye(3), t_mir_neg)["matched"] for md in ce_mir["proposed_modes"])
    mir_tril = ce_mir["budget"]["n_trilateration_proposals"]
    ce_inf = l2_res["L2_ce5_infeas_contradict"]["deterministic_result"]

    ce_l2 = {
        "slack": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce1_slack"]["deterministic_result"]["status"]},
        "axial": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce2_axial"]["deterministic_result"]["status"]},
        "sym_3a_physical_c2": {"n": 1, "expected": "UNIQUE_POSE", "status": l2_res["L2_ce3a_sym_c2"]["deterministic_result"]["status"], "physical_symmetry_verified": c2_fix["phys_3a_verif"]["is_physical_symmetry"]},
        "dup_3b_disjoint_2class": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce3b_dup_2cls"]["deterministic_result"]["status"], "asymmetric_non_symmetry_verified": (not c2_fix["phys_3b_verif"]["is_physical_symmetry"])},
        "empty": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": l2_res["L2_ce4_empty"]["deterministic_result"]["status"]},
        "infeasible_contradict_0p003_tol_0p001": {"n": 1, "expected": "REFUSED_INFEASIBLE", "status": ce_inf["status"], "infeasibility_kind": ce_inf.get("infeasibility_kind")},
        "coplanar_oxy_6dist": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce_oxy["status"], "found_both_plus_minus_h": oxy_both, "n_trilateration_proposals": ce_oxy["budget"]["n_trilateration_proposals"], "solved_via": "multistart_LM_not_3pt_trilateration"},
        "coplanar_3pt_mirror_trilateration": {"n": 1, "expected": "AMBIGUOUS_MULTI_CLASS", "status": ce_mir["status"], "found_both_plus_minus_h": mir_both, "n_trilateration_proposals": mir_tril},
    }
    l2_ce_pass = all(v["status"] == v["expected"] for v in ce_l2.values()) and ce_inf.get("infeasibility_kind") == "PROVEN_PAIRWISE_CONTRADICTION" and oxy_both and mir_both and mir_tril >= 2
    l2_pass = (not l2_m_cap_exhausted) and (len(l2_m_records) == 20) and (h_l2_2a == 20) and (h_l2_loc >= 16) and (l2_pair_s0["net"] is not None and l2_pair_s0["net"] >= 4) and (l2_pair_perm["net"] is not None and l2_pair_perm["net"] >= 4) and (l2_m_perm_unident == 0) and l2_ce_pass

    def _cond_sel(hits: int, cov: int) -> Dict[str, Any]:
        return {"covered": cov, "hits": hits, "conditional_selection_given_covered": (hits / float(cov)) if cov > 0 else None, "undefined_reason": ("ZERO_COVERED" if cov == 0 else None)}

    return {
        "layer1": layer1_dict,
        "layer2": {
            "subbook_2a_analytical": {
                "n_planned": 20, "n_accepted": len(l2_2a_records), "effective_denominator": 20,
                "generation_log": {"attempted": 20, "accepted": 20, "rejected_total": 0, "rejection_reasons": {}, "max_attempts_per_problem": 1, "cap_exhausted": False, "attempt_events": l2_2a_events},
                "hits": h_l2_2a, "pass": h_l2_2a == 20, "problems": l2_2a_records,
            },
            "subbook_2main_hetero": {
                "n_planned": 20, "n_accepted": len(l2_m_records), "effective_denominator": 20,
                "generation_log": {"attempted": l2_m_attempts, "accepted": len(l2_m_records), "rejected_total": l2_m_attempts - len(l2_m_records), "rejection_reasons": l2_m_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_L2, "cap_exhausted": l2_m_cap_exhausted, "attempt_events": l2_m_events},
                "per_arm_coverage_and_conditional_selection": {"S0": _cond_sel(h_l2_s0, cov_s0), "S_loc": _cond_sel(h_l2_loc, cov_loc), "S_perm": _cond_sel(h_l2_perm, cov_perm)},
                "S0_hits": h_l2_s0, "S_loc_hits": h_l2_loc, "S_perm_hits": h_l2_perm,
                "S_perm_status_breakdown": _infeas_breakdown(l2_perm_st_kinds),
                "paired_S_loc_vs_S0": l2_pair_s0, "paired_S_loc_vs_S_perm": l2_pair_perm,
                "perm_unidentified_count": l2_m_perm_unident,
                "max_certified_global_theta_deg": max((r["cert_theta_deg"] for r in l2_m_records), default=None),
                "max_certified_global_t_err": max((r["cert_t_err"] for r in l2_m_records), default=None),
                "problems": l2_m_records,
            },
            "subbook_2b_weak_noisy_exploratory": {
                "n_planned": 20, "n_accepted": len(l2_2b_records), "effective_denominator": 20,
                "generation_log": {"attempted": 20, "accepted": 20, "rejected_total": 0, "rejection_reasons": {}, "max_attempts_per_problem": 1, "cap_exhausted": False, "attempt_events": l2_2b_events},
                "exploratory_only": True,
                "composition": "2 dist_upper (+0.35L) + 1 3x3 air_patch (+0.30L); +/-0.015L hetero marker noise; randomized 12/60 contamination quota",
                "total_restraints": 60, "contamination_quota": 12, "contamination_attempts": c2b_att,
                "realized_wrong_restraints": c2b_wrong, "affected_problems": c2b_aff, "wrong_per_problem_hist": c2b_hist,
                "n_ambiguous": sum(1 for r in l2_2b_records if r["status"] == "AMBIGUOUS_MULTI_CLASS"),
                "n_unique_correct": sum(r["hit"] for r in l2_2b_records),
                "n_unique_wrong": sum(1 for r in l2_2b_records if r["status"] == "UNIQUE_POSE" and r["hit"] == 0),
                "n_refused_infeasible": sum(1 for r in l2_2b_records if r["status"] == "REFUSED_INFEASIBLE"),
                "problems": l2_2b_records,
            },
            "counterexamples": {"cases": ce_l2, "pass": l2_ce_pass},
            "layer2_pass": l2_pass,
        },
        "overall_pass": l1_pass and l2_pass,
    }


# ============================================================================
# Gate 0B-2: Conditional Scattering with Exact C4 Exchangeable Orbits!
# ============================================================================

def _curve_smoothness_norm(I_vec: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(I_vec, n=2)))


def _audit_sloc_role_exchangeability(P: np.ndarray, R_loc: np.ndarray, cands: List[Dict[str, Any]], loc_restraints: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Read-only blind S_loc role-identifiability regression check (closing Codex #1 §375.2!):
    Given ONLY anonymous candidates and loc_restraints (ZERO scattering), checks that every
    localization-compatible candidate has identical localization residual (~0) AND identical
    sorted multiset of pairwise SO(3) rotation angles {90, 90, 180} to the other 3 orbit members!
    Returns `unique_center_identifiable == False` iff all 4 orbit candidates are 100% symmetric!
    """
    compat = [c for c in cands if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in loc_restraints) <= FEAS_EPS]
    if len(compat) != 4:
        return {"n_loc_compat": len(compat), "symmetric_c4_orbit": False, "unique_center_identifiable": True}
    sigs = []
    for i in range(4):
        Ri = np.asarray(compat[i]["R"], dtype=np.float64)
        ti = np.asarray(compat[i]["t"], dtype=np.float64)
        loc_errs = tuple(round(abs(evaluate_restraint_value(r, P, R_loc, Ri, ti) - float(r["value"])), 8) for r in loc_restraints)
        ang_multiset = tuple(sorted(round(rot_angle_deg(Ri, np.asarray(compat[j]["R"], dtype=np.float64)), 4) for j in range(4) if j != i))
        sigs.append((loc_errs, ang_multiset))
    all_identical = (len(set(sigs)) == 1) and (sigs[0][1] == (90.0, 90.0, 180.0)) and all(e <= 1e-8 for e in sigs[0][0])
    return {"n_loc_compat": 4, "symmetric_c4_orbit": all_identical, "unique_center_identifiable": (not all_identical), "orbit_angle_signature": list(sigs[0][1])}


def run_gate0b2(ns: str, *, partial_progress: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    g2_tasks: Dict[str, Dict[str, Any]] = {}
    g2_hooks: Dict[str, Callable[[Dict[str, Any]], None]] = {}
    g2_meta, g2_events = [], []
    g2_rej: Dict[str, int] = {}
    gen_attempts = 0
    cap_exhausted = False
    scram_unident = 0
    sloc_role_leak_count = 0

    for idx in range(20):
        rng_geom = np.random.default_rng(derive_seed(ns, "0b2", "main_geom_v3", idx))
        rng_noise = np.random.default_rng(derive_seed(ns, "0b2", "main_noise_v3", idx))
        want_equal_rg = (idx < 6)
        built = False
        pa = 0
        while not built:
            if pa >= MAX_ATTEMPTS_PER_PROBLEM_G2:
                cap_exhausted = True
                break
            pa += 1; gen_attempts += 1
            P, R_loc = gen_nondegenerate_phantom(rng_geom)
            if want_equal_rg:
                P = P * np.array([1.8, 0.7, 0.5], dtype=np.float64)
                R_loc = R_loc * np.array([1.8, 0.6, 0.45], dtype=np.float64)
                R_loc -= np.mean(R_loc, axis=0, keepdims=True)
                com_r = int(rng_geom.integers(0, R_loc.shape[0]))
                R_loc[com_r] = np.zeros(3, dtype=np.float64)
                oth = [j for j in range(R_loc.shape[0]) if j != com_r]
                R_loc[oth] -= np.mean(R_loc[oth], axis=0)[None, :]
            else:
                R_loc -= np.mean(R_loc, axis=0, keepdims=True)
                com_r = -1

            P_w, R_w = np.ones(P.shape[0], dtype=np.float64), np.ones(R_loc.shape[0], dtype=np.float64)
            weights_all = np.concatenate([P_w, R_w])
            R_base = random_so3(rng_geom)
            t_base = rng_geom.uniform(-G2_DRAW_T_BOX, G2_DRAW_T_BOX, size=3)
            p_perm, r_perm = rng_geom.permutation(P.shape[0]), rng_geom.permutation(R_loc.shape[0])

            # Construct EXACT REGULAR C4 CYCLIC ORBIT {0, 90, 180, 270 deg} (100% exchangeable!)
            if want_equal_rg:
                axis = rng_geom.normal(size=3)
                axis = axis / float(np.linalg.norm(axis))
                orbit = [(project_so3(axis_angle_to_so3(axis, k * math.pi / 2.0) @ R_base), t_base.copy()) for k in range(4)]
                rgs = [compute_rg_from_coords(np.vstack([P, apply_pose(R_loc, Rk, tk)]), weights_all) for Rk, tk in orbit]
                if max(rgs) - min(rgs) > 1e-6:
                    g2_rej["RG_NOT_EQUAL"] = g2_rej.get("RG_NOT_EQUAL", 0) + 1
                    g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "RG_NOT_EQUAL"})
                    continue
                p0, p1 = int(p_perm[0]), int(p_perm[1])
                loc_rests = [
                    {"kind": "dist_exact", "p_idx": p0, "r_idx": com_r, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": p0, "r_idx": com_r}, P, R_loc, orbit[0][0], orbit[0][1]), "tol": 0.06 * SCALE_L},
                    {"kind": "dist_exact", "p_idx": p1, "r_idx": com_r, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": p1, "r_idx": com_r}, P, R_loc, orbit[0][0], orbit[0][1]), "tol": 0.06 * SCALE_L},
                ]
            else:
                p0, p1, r0, r1 = int(p_perm[0]), int(p_perm[1]), int(r_perm[0]), int(r_perm[1])
                b0_w = t_base + R_base @ R_loc[r0]
                b1_w = t_base + R_base @ R_loc[r1]
                hinge_axis = b1_w - b0_w
                if float(np.linalg.norm(hinge_axis)) < 0.2 * SCALE_L:
                    g2_rej["SHORT_HINGE_AXIS"] = g2_rej.get("SHORT_HINGE_AXIS", 0) + 1
                    g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "SHORT_HINGE_AXIS"})
                    continue
                orbit = []
                for k in range(4):
                    Rk = project_so3(axis_angle_to_so3(hinge_axis, k * math.pi / 2.0) @ R_base)
                    tk = b0_w - Rk @ R_loc[r0]
                    orbit.append((Rk, tk))
                if any(not np.all(np.abs(tk) <= G2_DRAW_T_BOX) for _, tk in orbit):
                    g2_rej["ORBIT_OUTSIDE_BOX"] = g2_rej.get("ORBIT_OUTSIDE_BOX", 0) + 1
                    g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "ORBIT_OUTSIDE_BOX"})
                    continue
                loc_rests = [
                    {"kind": "dist_exact", "p_idx": p0, "r_idx": r0, "value": float(np.linalg.norm(b0_w - P[p0])), "tol": 0.06 * SCALE_L},
                    {"kind": "dist_exact", "p_idx": p1, "r_idx": r1, "value": float(np.linalg.norm(b1_w - P[p1])), "tol": 0.06 * SCALE_L},
                ]

            if any(not poses_disjoint_under_symmetry(orbit[i][0], orbit[i][1], orbit[j][0], orbit[j][1], sep_t=0.25 * SCALE_L, sep_deg=35.0) for i in range(4) for j in range(i + 1, 4)):
                g2_rej["ORBIT_NOT_DISJOINT"] = g2_rej.get("ORBIT_NOT_DISJOINT", 0) + 1
                g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "ORBIT_NOT_DISJOINT"})
                continue

            # Lock full 64-candidate library FIRST and verify NO accidental extra distractor satisfies loc_rests!
            forced_orbit = [(orbit[k][0], orbit[k][1], f"orb_{k}") for k in range(4)]
            cands, cls_map = gen_disjoint_candidate_library_with_forced(rng_geom, 64, forced_orbit, t_box=G2_DRAW_T_BOX)
            loc_compat = [c for c in cands if max(restraint_violation(r, P, R_loc, np.asarray(c["R"]), np.asarray(c["t"])) for r in loc_rests) <= FEAS_EPS]
            if len(loc_compat) != 4:
                g2_rej["EXTRA_DISTRACTOR_LOC_COMPAT"] = g2_rej.get("EXTRA_DISTRACTOR_LOC_COMPAT", 0) + 1
                g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": "EXTRA_DISTRACTOR_LOC_COMPAT"})
                continue

            # SYMMETRIC NOISE-FREE CERTIFICATE across ALL 4 orbit poses (ZERO noise RNG consumed before pass!)
            orbit_clean_work = [_compute_noisefree_hetero_curve(P, P_w, R_loc, R_w, Rk, tk, Q_WORK) for Rk, tk in orbit]
            orbit_coarse_work = [debye_scattering(np.vstack([P, apply_pose(R_loc, Rk, tk)]), weights_all, Q_WORK, SIGMA_WORK_FF) for Rk, tk in orbit]
            sym_ok = True
            sym_min_sep = float("inf")
            sym_min_gap = float("inf")
            sym_fail_reason = ""
            for i in range(4):
                cov_i = build_ar1_cov(orbit_clean_work[i], rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1)
                ft = whitened_nuisance_fit(orbit_clean_work[i], orbit_coarse_work[i], Q_WORK, cov_i)
                if ft["chi2"] / float(max(1, Q_WORK_N - ft["nuisance_dim"])) > 2.0:
                    sym_ok = False; sym_fail_reason = "NOISEFREE_MODEL_MISMATCH"; break
                for j in range(4):
                    if i == j: continue
                    fc = whitened_nuisance_fit(orbit_clean_work[i], orbit_coarse_work[j], Q_WORK, cov_i)
                    dp = float(np.linalg.norm(ft["m_perp_bg"] - fc["m_perp_bg"]))
                    cg = float(fc["chi2"] - ft["chi2"])
                    sym_min_sep = min(sym_min_sep, dp)
                    sym_min_gap = min(sym_min_gap, cg)
                    if dp < 10.0 or cg < 25.0:
                        sym_ok = False; sym_fail_reason = "NOISEFREE_SYMMETRIC_SEP_TOO_SMALL"; break
                if not sym_ok:
                    break
            if not sym_ok:
                g2_rej[sym_fail_reason] = g2_rej.get(sym_fail_reason, 0) + 1
                g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "REJECTED", "reason": sym_fail_reason})
                continue

            # ACCEPTED! Library is locked & symmetric -> NOW draw true_member ~ Uniform({0, 1, 2, 3})
            # and draw single noisy AR(1) realization from SEPARATE rng_noise stream!
            g2_events.append({"attempt_idx": gen_attempts, "problem_idx": idx, "outcome": "ACCEPTED", "reason": None})
            role_audit = _audit_sloc_role_exchangeability(P, R_loc, cands, loc_rests)
            if role_audit["unique_center_identifiable"]:
                sloc_role_leak_count += 1

            true_member = int(rng_noise.integers(0, 4))
            R_t, t_t = orbit[true_member]
            t_cls = cls_map[f"orb_{true_member}"]
            I_clean_full = _compute_noisefree_hetero_curve(P, P_w, R_loc, R_w, R_t, t_t, Q_FULL)
            sim_true = _draw_noisy_scattering_from_clean(rng_noise, I_clean_full)
            I_obs, cov_work_obs = sim_true["I_obs"], sim_true["cov_work_obs"]

            # 100% BLIND conditional working-side S_loc + S_scram control (scale/cov/smoothness matched!)
            best_work_cls, best_work_chi2 = None, float("inf")
            by_cls_compat: Dict[str, Dict[str, Any]] = {}
            for c in loc_compat:
                Rc, tc = np.asarray(c["R"], dtype=np.float64), np.asarray(c["t"], dtype=np.float64)
                I_m = debye_scattering(np.vstack([P, apply_pose(R_loc, Rc, tc)]), weights_all, Q_WORK, SIGMA_WORK_FF)
                fw = whitened_nuisance_fit(I_obs[:Q_WORK_N], I_m, Q_WORK, cov_work_obs)
                cls = str(c["equiv_class"])
                by_cls_compat[cls] = {"chi2": fw["chi2"], "cand": c}
                if fw["chi2"] < best_work_chi2:
                    best_work_chi2, best_work_cls = fw["chi2"], cls

            legal_pool = sorted(cls for cls in by_cls_compat.keys() if cls != best_work_cls)
            scram_legal = False
            scram_rec: Optional[Dict[str, Any]] = None
            scram_attempts = 0
            scram_reject_reasons: List[str] = []
            scram_audit: Dict[str, Any] = {
                "legal": False, "source_loc_compat": False, "pool_size": len(legal_pool),
                "selection_procedure": "random_permutation_first_match_single_try_per_candidate",
                "scram_attempts": 0, "scram_reject_reasons": [],
                "best_work_cls_is_true": (best_work_cls == t_cls), "accidental_true_source": None,
                "smoothness_ratio": None, "cov_frob_ratio": None,
            }
            if legal_pool:
                perm_pool = [legal_pool[int(k)] for k in rng_noise.permutation(len(legal_pool))]
                for chosen_scram_cls in perm_pool:
                    scram_attempts += 1
                    sc_cand = by_cls_compat[chosen_scram_cls]["cand"]
                    I_sc_clean = _compute_noisefree_hetero_curve(P, P_w, R_loc, R_w, np.asarray(sc_cand["R"], dtype=np.float64), np.asarray(sc_cand["t"], dtype=np.float64), Q_FULL)
                    alpha_matched = max(1e-3, float(I_obs[0]) / max(float(I_sc_clean[0]), 1e-12))
                    sim_sc = _draw_noisy_scattering_from_clean(rng_noise, I_sc_clean, alpha_override=alpha_matched)
                    sm_r = _curve_smoothness_norm(sim_sc["I_obs"][:Q_WORK_N]) / max(_curve_smoothness_norm(I_obs[:Q_WORK_N]), 1e-12)
                    cv_r = float(np.linalg.norm(sim_sc["cov_work_obs"], ord="fro")) / max(float(np.linalg.norm(cov_work_obs, ord="fro")), 1e-12)
                    reasons_here: List[str] = []
                    if float(np.max(np.abs(sim_sc["I_obs"][:Q_WORK_N] - I_obs[:Q_WORK_N]))) <= 1e-6:
                        reasons_here.append("CURVE_TOO_CLOSE_TO_I_WORK")
                    if not (SCRAM_SMOOTH_RATIO_MIN <= sm_r <= SCRAM_SMOOTH_RATIO_MAX):
                        reasons_here.append("SMOOTHNESS_RATIO_OUT_OF_BOUNDS")
                    if not (SCRAM_COV_RATIO_MIN <= cv_r <= SCRAM_COV_RATIO_MAX):
                        reasons_here.append("COV_FROB_RATIO_OUT_OF_BOUNDS")
                    if not reasons_here:
                        scram_legal = True
                        scram_rec = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": loc_rests, "I_full": sim_sc["I_obs"], "cov_work": sim_sc["cov_work_obs"]}
                        scram_audit = {
                            "legal": True, "source_loc_compat": True, "pool_size": len(legal_pool),
                            "selection_procedure": "random_permutation_first_match_single_try_per_candidate",
                            "scram_attempts": scram_attempts, "scram_reject_reasons": scram_reject_reasons,
                            "best_work_cls_is_true": (best_work_cls == t_cls),
                            "accidental_true_source": (chosen_scram_cls == t_cls),
                            "smoothness_ratio": round(sm_r, 4), "cov_frob_ratio": round(cv_r, 4),
                        }
                        break
                    scram_reject_reasons.append("+".join(reasons_here))
            if not scram_legal:
                scram_audit["scram_attempts"] = scram_attempts
                scram_audit["scram_reject_reasons"] = scram_reject_reasons
                scram_unident += 1

            sealed_rec = {"P": P, "P_w": P_w, "R_loc": R_loc, "R_w": R_w, "candidates": cands, "loc_restraints": loc_rests, "I_full": I_obs, "cov_work": cov_work_obs}
            tk_loc, tk_jnt, tk_scr = f"G2_m_{idx:02d}_LOC", f"G2_m_{idx:02d}_JNT", f"G2_m_{idx:02d}_SCR"
            g2_tasks[tk_loc] = _serialize_0b2_blind(sealed_rec, include_scattering=False)
            g2_tasks[tk_jnt] = _serialize_0b2_blind(sealed_rec, include_scattering=True)
            g2_hooks[tk_loc] = lambda r, _P=P, _Pw=P_w, _R=R_loc, _Rw=R_w, _cs=cands, _lr=loc_rests, _tk=tk_loc: verify_full_0b2_output(r, P=_P, P_w=_Pw, R_local=_R, R_w=_Rw, candidates=_cs, loc_restraints=_lr, I_work=None, cov_work=None, context_tag=_tk)
            g2_hooks[tk_jnt] = lambda r, _P=P, _Pw=P_w, _R=R_loc, _Rw=R_w, _cs=cands, _lr=loc_rests, _Iw=I_obs[:Q_WORK_N], _Cw=cov_work_obs, _tk=tk_jnt: verify_full_0b2_output(r, P=_P, P_w=_Pw, R_local=_R, R_w=_Rw, candidates=_cs, loc_restraints=_lr, I_work=_Iw, cov_work=_Cw, context_tag=_tk)
            if scram_legal and scram_rec is not None:
                g2_tasks[tk_scr] = _serialize_0b2_blind(scram_rec, include_scattering=True)
                g2_hooks[tk_scr] = lambda r, _P=P, _Pw=P_w, _R=R_loc, _Rw=R_w, _cs=cands, _lr=loc_rests, _Iw=scram_rec["I_full"][:Q_WORK_N], _Cw=scram_rec["cov_work"], _tk=tk_scr: verify_full_0b2_output(r, P=_P, P_w=_Pw, R_local=_R, R_w=_Rw, candidates=_cs, loc_restraints=_lr, I_work=_Iw, cov_work=_Cw, context_tag=_tk)
            g2_meta.append({
                "idx": idx, "attempts": pa, "equal_rg": want_equal_rg, "true_orbit_member": true_member,
                "role_audit": role_audit, "P": P, "R_loc": R_loc, "weights_all": weights_all,
                "R_t": R_t, "t_t": t_t, "I_hold_obs": I_obs[Q_WORK_N:],
                "sym_min_delta_pair_noisefree": round(sym_min_sep, 6), "sym_min_chi2_gap_noisefree": round(sym_min_gap, 6),
                "scram_audit": scram_audit, "tk_loc": tk_loc, "tk_jnt": tk_jnt, "tk_scr": tk_scr if scram_legal else None,
            })
            built = True

    # 5 Mandatory Counterexamples (immediate HardStop on ANY false-unique!)
    rng_ce = np.random.default_rng(derive_seed(ns, "0b2", "ce_v3"))
    oxy = build_coplanar_oxy_counterexample(h=0.4 * SCALE_L, L=SCALE_L)
    cands_oxy, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(oxy["R_pos"], oxy["t_pos"], "p"), (oxy["R_neg"], oxy["t_neg"], "n")], t_box=G2_DRAW_T_BOX)
    w_oxy = np.ones(3, dtype=np.float64)
    I_oxy_p = debye_scattering(np.vstack([oxy["P"], apply_pose(oxy["R_local"], oxy["R_pos"], oxy["t_pos"])]), np.concatenate([w_oxy, w_oxy]), Q_FULL, SIGMA_WORK_FF)
    I_oxy_n = debye_scattering(np.vstack([oxy["P"], apply_pose(oxy["R_local"], oxy["R_neg"], oxy["t_neg"])]), np.concatenate([w_oxy, w_oxy]), Q_FULL, SIGMA_WORK_FF)
    if float(np.max(np.abs(I_oxy_p - I_oxy_n))) >= 1e-12:
        raise RuntimeError("ERR_OXY_SCAT_NOT_IDENTICAL")

    P_cm, R_cm = gen_nondegenerate_phantom(rng_ce)
    P_w_cm, R_w_zero, R_w_tiny = np.ones(P_cm.shape[0]), np.zeros(R_cm.shape[0]), np.full(R_cm.shape[0], 0.004)
    R_cm1, t_cm1 = random_so3(rng_ce), np.array([0.4 * SCALE_L, 0.2 * SCALE_L, -0.3 * SCALE_L])
    R_cm2 = axis_angle_to_so3([0.0, 1.0, 0.0], math.pi * 0.7) @ R_cm1
    cands_cm, _ = gen_disjoint_candidate_library_with_forced(rng_ce, 16, [(R_cm1, t_cm1, "cm1"), (R_cm2, t_cm1.copy(), "cm2")], t_box=G2_DRAW_T_BOX)
    sim_cm = _draw_noisy_scattering_from_clean(rng_ce, _compute_noisefree_hetero_curve(P_cm, P_w_cm, R_cm, R_w_zero, R_cm1, t_cm1, Q_FULL))
    sim_nd = _draw_noisy_scattering_from_clean(rng_ce, _compute_noisefree_hetero_curve(P_cm, P_w_cm, R_cm, R_w_tiny, R_cm1, t_cm1, Q_FULL))
    I_inf = I_oxy_p[:Q_WORK_N] * (1.0 + 0.55 * np.sin(10.0 * Q_WORK))
    rests_1cls = [{"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P_cm, R_cm, R_cm1, t_cm1), "tol": 1e-4 * SCALE_L} for k in range(6)]
    I_cm_unit = debye_scattering(np.vstack([P_cm, apply_pose(R_cm, R_cm1, t_cm1)]), np.ones(P_cm.shape[0] + R_cm.shape[0]), Q_WORK, SIGMA_WORK_FF)
    I_cm_corrupt = I_cm_unit * (1.0 + 0.65 * np.sin(12.0 * Q_WORK))

    g2_ce_defs = [
        ("G2_ce1_oxy_twin", oxy["P"], w_oxy, oxy["R_local"], w_oxy, cands_oxy, oxy["restraints"], I_oxy_p[:Q_WORK_N], build_ar1_cov(I_oxy_p[:Q_WORK_N])),
        ("G2_ce2_contrast_matched", P_cm, P_w_cm, R_cm, R_w_zero, cands_cm, [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}], sim_cm["I_obs"][:Q_WORK_N], sim_cm["cov_work_obs"]),
        ("G2_ce3_near_deg", P_cm, P_w_cm, R_cm, R_w_tiny, cands_cm, [{"kind": "dist_upper", "p_idx": 0, "r_idx": 0, "upper_bound": 20.0 * SCALE_L, "tol": 0.0}], sim_nd["I_obs"][:Q_WORK_N], sim_nd["cov_work_obs"]),
        ("G2_ce4_infeas_multi", oxy["P"], w_oxy, oxy["R_local"], w_oxy, cands_oxy, oxy["restraints"], I_inf, build_ar1_cov(I_oxy_p[:Q_WORK_N])),
        ("G2_ce5_single_loc_infeas_scat", P_cm, P_w_cm, R_cm, np.ones(R_cm.shape[0]), cands_cm, rests_1cls, I_cm_corrupt, build_ar1_cov(I_cm_unit)),
    ]
    for tk, Pc, Pwc, Rc, Rwc, cc, lr, Iw, Cw in g2_ce_defs:
        g2_tasks[tk] = {"task": "gate0b2_scat", "P_coords": Pc.tolist(), "P_weights": Pwc.tolist(), "R_local_coords": Rc.tolist(), "R_weights": Rwc.tolist(), "scale_L": SCALE_L, "candidates": cc, "loc_restraints": lr, "q_work": Q_WORK.tolist(), "I_work": Iw.tolist(), "cov_work": Cw.tolist(), "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP}
        g2_hooks[tk] = lambda r, _P=Pc, _Pw=Pwc, _R=Rc, _Rw=Rwc, _cs=cc, _lr=lr, _Iw=Iw, _Cw=Cw, _tk=tk: verify_full_0b2_output(r, P=_P, P_w=_Pw, R_local=_R, R_w=_Rw, candidates=_cs, loc_restraints=_lr, I_work=_Iw, cov_work=_Cw, forbid_unique_hard_stop=True, context_tag=_tk)

    if partial_progress is not None:
        partial_progress["gate_0b2_partial"] = {
            "main_20_generation_log": {"attempted": gen_attempts, "accepted": len(g2_meta), "rejected_total": gen_attempts - len(g2_meta), "rejection_reasons": dict(g2_rej), "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G2, "cap_exhausted": cap_exhausted, "attempt_events": list(g2_events)},
        }

    g2_res = _run_shuffled_isolated_tasks_with_immediate_verify(np.random.default_rng(derive_seed(ns, "0b2", "G2_shuffle_v3")), g2_tasks, g2_hooks)

    g2_records, loc_vec, jnt_vec, scr_vec, hold_vals = [], [], [], [], []
    hold_undef = 0
    for m in g2_meta:
        rl_w, rj_w = g2_res[m["tk_loc"]], g2_res[m["tk_jnt"]]
        rl, rj = rl_w["deterministic_result"], rj_w["deterministic_result"]
        sc_l, sc_j = _score_verified_pose(rl, m["R_t"], m["t_t"]), _score_verified_pose(rj, m["R_t"], m["t_t"])
        if m["tk_scr"] is not None:
            rs_w = g2_res[m["tk_scr"]]
            rs = rs_w["deterministic_result"]
            sc_s = _score_verified_pose(rs, m["R_t"], m["t_t"])
            scr_entry = {
                "status": rs["status"], "hit": sc_s["hit"], "chi2_per_dof": rs.get("chi2_per_dof"),
                "budget": rs["budget"], "input_sha256": rs_w["input_sha256"], "output_sha256": rs_w["det_result_sha256"],
                "trajectory_digest": rs["trajectory_digest"], "control_audit": m["scram_audit"],
            }
            scr_vec.append(sc_s["hit"])
        else:
            scr_entry = {"status": "UNIDENTIFIED", "hit": None, "chi2_per_dof": None, "budget": None, "input_sha256": None, "output_sha256": None, "trajectory_digest": None, "control_audit": m["scram_audit"]}
            scr_vec.append(None)
        loc_vec.append(sc_l["hit"]); jnt_vec.append(sc_j["hit"])

        qh_val: Optional[float] = None
        qh_undef: Optional[str] = None
        if rj["status"] == "UNIQUE_POSE" and rj["R"] is not None:
            I_hm = debye_scattering(np.vstack([m["P"], apply_pose(m["R_loc"], np.asarray(rj["R"]), np.asarray(rj["t"]))]), m["weights_all"], Q_HOLD, SIGMA_WORK_FF)
            I_hp = float(rj["fitted_alpha"]) * I_hm + float(rj["fitted_beta0"]) + float(rj["fitted_beta1"]) * Q_HOLD
            L_h = np.linalg.cholesky(build_ar1_cov(I_hp, rel_sigma=SCAT_REL_NOISE, rho=SCAT_RHO_AR1))
            z_h = np.linalg.solve(L_h, m["I_hold_obs"] - I_hp)
            qh_val = round(float(np.dot(z_h, z_h)) / float(len(Q_HOLD)), 6)
            hold_vals.append(qh_val)
        else:
            hold_undef += 1
            qh_undef = str(rj["status"])

        g2_records.append({
            "idx": m["idx"], "attempts": m["attempts"], "equal_rg": m["equal_rg"], "true_orbit_member": m["true_orbit_member"],
            "sloc_role_exchangeability_audit": m["role_audit"],
            "cert_sym_noisefree_delta_pair": m["sym_min_delta_pair_noisefree"], "cert_sym_noisefree_chi2_gap": m["sym_min_chi2_gap_noisefree"],
            "S_loc": {"status": rl["status"], "hit": sc_l["hit"], "budget": rl["budget"], "input_sha256": rl_w["input_sha256"], "output_sha256": rl_w["det_result_sha256"], "trajectory_digest": rl["trajectory_digest"]},
            "Joint": {
                "status": rj["status"], "hit": sc_j["hit"], "chi2_per_dof": rj.get("chi2_per_dof"), "dof_work": rj.get("dof_work"),
                "nuisance_active_set": rj.get("nuisance_active_set"), "delta_pair": rj.get("delta_pair"), "chi2_gap": rj.get("chi2_gap"),
                "weak_subspace_jacobian_audit": rj.get("weak_subspace_jacobian_audit"), "budget": rj["budget"],
                "input_sha256": rj_w["input_sha256"], "output_sha256": rj_w["det_result_sha256"], "trajectory_digest": rj["trajectory_digest"],
            },
            "S_loc_plus_scram": scr_entry,
            "secondary_qhold_frozen_oneshot_chi2_per_pt": qh_val, "secondary_qhold_undefined_reason": qh_undef,
        })

    h_loc, h_jnt = sum(loc_vec), sum(jnt_vec)
    h_scr = sum(x for x in scr_vec if x is not None)
    pair_loc, pair_scr = _paired_comparison_stats(jnt_vec, loc_vec), _paired_comparison_stats(jnt_vec, scr_vec)

    ce1, ce2, ce3, ce4, ce5 = (g2_res[k]["deterministic_result"] for k in ("G2_ce1_oxy_twin", "G2_ce2_contrast_matched", "G2_ce3_near_deg", "G2_ce4_infeas_multi", "G2_ce5_single_loc_infeas_scat"))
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
        (not cap_exhausted) and (len(g2_records) == 20) and (sloc_role_leak_count == 0)
        and (h_jnt >= 16) and (pair_loc["net"] is not None and pair_loc["net"] >= 4)
        and (pair_scr["net"] is not None and pair_scr["net"] >= 4) and (scram_unident == 0) and g2_ce_pass
    )
    return {
        "main_20": {
            "n_planned": 20, "n_accepted": len(g2_records), "effective_denominator": 20,
            "generation_log": {"attempted": gen_attempts, "accepted": len(g2_records), "rejected_total": gen_attempts - len(g2_records), "rejection_reasons": g2_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G2, "cap_exhausted": cap_exhausted, "attempt_events": g2_events},
            "orbit_exchangeability_summary": {"all_20_symmetric_c4_orbit": (sloc_role_leak_count == 0), "sloc_unique_center_identifiable_count": sloc_role_leak_count},
            "certificate_semantics": "symmetric_4class_noise_free_relative_pairwise_separation_under_prelocked_gaussian_AR1_model",
            "n_equal_rg_problems": sum(1 for r in g2_records if r["equal_rg"]),
            "equal_rg_joint_hits": sum(r["Joint"]["hit"] for r in g2_records if r["equal_rg"]),
            "S_loc_alone_hits": h_loc, "Joint_hits": h_jnt, "S_loc_plus_scram_hits": h_scr,
            "paired_Joint_vs_S_loc": pair_loc, "paired_Joint_vs_S_loc_plus_scram": pair_scr,
            "scram_unidentified_count": scram_unident,
            "scram_conditional_cross_tab": {
                "best_work_is_true_count": sum(1 for r in g2_records if r["S_loc_plus_scram"]["control_audit"]["best_work_cls_is_true"]),
                "accidental_true_source_count": sum(1 for r in g2_records if r["S_loc_plus_scram"]["control_audit"]["accidental_true_source"] is True),
                "min_cov_frob_ratio": min((r["S_loc_plus_scram"]["control_audit"]["cov_frob_ratio"] for r in g2_records if r["S_loc_plus_scram"]["control_audit"]["cov_frob_ratio"] is not None), default=None),
                "max_cov_frob_ratio": max((r["S_loc_plus_scram"]["control_audit"]["cov_frob_ratio"] for r in g2_records if r["S_loc_plus_scram"]["control_audit"]["cov_frob_ratio"] is not None), default=None),
                "min_smoothness_ratio": min((r["S_loc_plus_scram"]["control_audit"]["smoothness_ratio"] for r in g2_records if r["S_loc_plus_scram"]["control_audit"]["smoothness_ratio"] is not None), default=None),
                "max_smoothness_ratio": max((r["S_loc_plus_scram"]["control_audit"]["smoothness_ratio"] for r in g2_records if r["S_loc_plus_scram"]["control_audit"]["smoothness_ratio"] is not None), default=None),
            },
            "min_proj_weak_s_max_on_joint": min((float(r["Joint"]["weak_subspace_jacobian_audit"]["proj_weak_s_max"]) for r in g2_records), default=None),
            "secondary_qhold_diagnostic": {
                "dof_per_problem": len(Q_HOLD), "frozen_working_params_zero_qhold_refit": True, "ar1_adjacent_bin_rho": SCAT_RHO_AR1,
                "n_valid": len(hold_vals), "n_undefined": hold_undef,
                "mean_chi2_per_pt_over_valid": round(float(np.mean(hold_vals)), 6) if hold_vals else None,
                "undefined_reason": ("NO_VALID_UNIQUE_JOINTS" if not hold_vals else None),
            },
            "problems": g2_records,
        },
        "counterexamples": {"cases": ce_g2, "pass": g2_ce_pass},
        "overall_pass": g2_pass,
    }


# ============================================================================
# Gate 0B-3: Active Minimal Additional Reading (Independent Commit & Echo Verify!)
# ============================================================================

def _independent_verifier_compat_classes(sealed_ivs: Dict[str, Tuple[Fraction, Fraction]], sealed_c2c: Dict[str, str], y: Fraction) -> List[str]:
    """Independent verifier-side inline compatibility computation (does NOT call worker's helper!)."""
    out = set()
    for cid, (lo, hi) in sealed_ivs.items():
        if lo <= y <= hi:
            out.add(sealed_c2c[cid])
    return sorted(out)


def verify_0b3_commitment_strict(
    com: Dict[str, Any],
    *,
    compat_candidates: List[Dict[str, str]],
    sealed_catalog: Dict[str, Dict[str, Any]],
    blind_catalog: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    INDEPENDENT VERIFIER COMMITMENT & OPTIMAL-SELECTION CHECK (closing Codex #1 §375.4 & §377.3!):
      - Reconstructs expected frozen_state and expected commit_sha256 strictly from the SEALED catalog.
      - When blind_catalog is provided, ALSO independently recomputes the exact optimal probe selection
        and priority_rank tie-breaking across the entire catalog, verifying d_star == expected_best_pid!
      - Immediately raises HardStopError on ANY probe ID, optimality, frozen_state, or commit_sha256 mismatch!
    """
    d_star = str(com.get("committed_probe_id"))
    if d_star not in sealed_catalog:
        raise HardStopError("ERR_0B3_COMMIT_UNKNOWN_PROBE_ID", {"d_star": d_star})
    expected_cands = sorted([{"cid": str(c["cid"]), "equiv_class": str(c["equiv_class"])} for c in compat_candidates], key=lambda x: x["cid"])
    expected_ivs = {k: list(v) for k, v in sorted(sealed_catalog[d_star]["cand_intervals_str"].items())}
    expected_fs = {"committed_probe_id": d_star, "compat_candidates": expected_cands, "cand_intervals": expected_ivs}
    expected_sha = sha256_canonical(expected_fs)

    ret_fs = com.get("frozen_state")
    ret_sha = str(com.get("commit_sha256"))
    if not isinstance(ret_fs, dict) or canonical_json_bytes(ret_fs) != canonical_json_bytes(expected_fs):
        raise HardStopError("ERR_0B3_FROZEN_STATE_TAMPER", {"d_star": d_star, "ret_fs_pid": (ret_fs.get("committed_probe_id") if isinstance(ret_fs, dict) else None)})
    if ret_sha != expected_sha:
        raise HardStopError("ERR_0B3_COMMIT_SHA_MISMATCH", {"ret_sha": ret_sha, "expected_sha": expected_sha})

    bud = com.get("budget")
    if not isinstance(bud, dict) or not _is_exact_int(bud.get("n_compat_candidates"), len(expected_cands)):
        raise HardStopError("ERR_0B3_COMMIT_BUDGET_MISMATCH", {"ret_budget": bud, "exp_compat": len(expected_cands)})
    if blind_catalog is not None:
        if not _is_exact_int(bud.get("n_catalog_probes"), len(blind_catalog)):
            raise HardStopError("ERR_0B3_COMMIT_BUDGET_MISMATCH", {"ret_budget": bud, "exp_catalog_probes": len(blind_catalog)})
    elif not _is_nonneg_int(bud.get("n_catalog_probes")):
        raise HardStopError("ERR_0B3_COMMIT_BUDGET_MISMATCH", {"ret_budget": bud})

    if blind_catalog is not None:
        c2c = {str(c["cid"]): str(c["equiv_class"]) for c in expected_cands}
        scored_opt = []
        for item in blind_catalog:
            pid = str(item["probe_id"])
            prio = int(item["priority_rank"])
            ivs_p = {str(cid): parse_rat_interval(v) for cid, v in item["cand_intervals"].items() if str(cid) in c2c}
            m = worst_case_surviving_classes_blind_exact(ivs_p, c2c)
            skey = (m["w_max"], -m["n_isolated_classes"], -m["min_gap"], tuple(-g for g in m["sorted_gaps_asc"]), -m["center_spread"], prio)
            scored_opt.append((skey, pid))
        scored_opt.sort(key=lambda x: x[0])
        exp_best_pid = scored_opt[0][1]
        if d_star != exp_best_pid:
            raise HardStopError("ERR_0B3_COMMIT_NONOPTIMAL_OR_WRONG_TIE_PROBE", {"ret_pid": d_star, "exp_pid": exp_best_pid})

    return {"committed_probe_id": d_star, "frozen_state": expected_fs, "commit_sha256": expected_sha}


def verify_and_adjudicate_0b3_branch_response(
    dec: Dict[str, Any],
    *,
    expected_pid: str,
    expected_commit_sha: str,
    expected_y_rat_str: str,
    sealed_cand_ivs: Dict[str, Tuple[Fraction, Fraction]],
    sealed_cand_to_class: Dict[str, str],
    y_rat: Fraction,
    true_world_class: Optional[str],
    immediate_hard_stop: bool = False,
) -> Dict[str, Any]:
    """
    INDEPENDENT VERIFIER full re-check of a single worker decode response (closing Codex #1 §375.4 #2–#3!):
      - Verifies committed_probe_id, commit_sha256, AND y_obs_rat echo!
      - Independently computes true_C via `_independent_verifier_compat_classes`!
      - When `immediate_hard_stop=True` (all live books), IMMEDIATELY raises HardStopError at the
        VERY FIRST violation instead of continuing to thousands of subsequent branches!
    """
    true_C = _independent_verifier_compat_classes(sealed_cand_ivs, sealed_cand_to_class, y_rat)
    expected_dec = exact_decoder_decision(true_C)
    ret_status = str(dec.get("status"))
    ret_sel = dec.get("selected_class")
    ret_cc = sorted(str(x) for x in (dec.get("compatible_classes") or []))
    pid_ok = (str(dec.get("committed_probe_id")) == expected_pid)
    sha_ok = (str(dec.get("commit_sha256")) == expected_commit_sha)
    y_echo_ok = (str(dec.get("y_obs_rat")) == expected_y_rat_str)

    status_ok = (ret_status == expected_dec["status"])
    sel_ok = (ret_sel == expected_dec["selected_class"])
    cc_ok = (ret_cc == true_C)
    bud = dec.get("budget")
    budget_ok = (
        True if (not immediate_hard_stop) else (
            isinstance(bud, dict)
            and _is_exact_int(bud.get("n_cand_intervals_checked"), len(sealed_cand_ivs))
            and _is_exact_int(bud.get("n_compat_classes"), len(true_C))
        )
    )
    exact_match = pid_ok and sha_ok and y_echo_ok and status_ok and sel_ok and cc_ok and budget_ok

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

    if immediate_hard_stop and (not exact_match or wrong_unique or true_eliminated or empty_accepted or single_class_abstained or multi_class_unique or dropped_compat):
        raise HardStopError(
            "ERR_0B3_BRANCH_VERIFIER_HARD_STOP",
            {
                "pid_ok": pid_ok, "sha_ok": sha_ok, "y_echo_ok": y_echo_ok, "budget_ok": budget_ok, "expected_y": expected_y_rat_str,
                "ret_y": dec.get("y_obs_rat"), "ret_budget": dec.get("budget"), "true_C": true_C, "ret_status": ret_status, "ret_cc": ret_cc,
                "wrong_unique": wrong_unique, "true_eliminated": true_eliminated, "single_class_abstained": single_class_abstained,
                "multi_class_unique": multi_class_unique, "worker_calls_at_abort": _WORKER_AUDIT.n_calls,
            },
        )

    ok_world = int(exact_match and ret_status == "UNIQUE_CLASS" and (true_world_class is None or ret_sel == true_world_class))
    return {
        "exact_match": exact_match, "ok_world": ok_world, "true_C_len": len(true_C), "ret_status": ret_status,
        "abstained": int(ret_status != "UNIQUE_CLASS"), "wrong_unique": wrong_unique, "true_eliminated": true_eliminated,
        "empty_accepted": empty_accepted, "single_class_abstained": single_class_abstained,
        "multi_class_unique": multi_class_unique, "dropped_compatible_class": dropped_compat, "y_echo_ok": y_echo_ok,
    }


def _eval_0b3_probe_via_isolated_worker_branches(
    verified_fs: Dict[str, Any],
    verified_commit_sha: str,
    sealed_cand_ivs: Dict[str, Tuple[Fraction, Fraction]],
    sealed_cand_to_class: Dict[str, str],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_allowed_iv: Tuple[Fraction, Fraction],
    world_neg_allowed_iv: Tuple[Fraction, Fraction],
    *,
    decoder_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    immediate_hard_stop: bool = True,
) -> Dict[str, Any]:
    expected_pid = str(verified_fs["committed_probe_id"])
    all_ivs = list(sealed_cand_ivs.values()) + [world_pos_allowed_iv, world_neg_allowed_iv]
    test_pts = enumerate_interval_partition_exact(all_ivs)
    rem_hist: Dict[str, int] = {}
    totals = {
        "wrong_unique": 0, "true_eliminated": 0, "empty_accepted": 0,
        "single_class_abstained": 0, "multi_class_unique": 0,
        "dropped_compatible_class": 0, "abstentions": 0, "verifier_exact_match": True,
    }

    def _run_world(w_cls: str, w_iv: Tuple[Fraction, Fraction], world_lbl: str) -> Tuple[int, int]:
        ok_all = 1
        n_chk = 0
        for tp in test_pts:
            y_rat = tp["y"]
            if point_in_closed_interval_exact(y_rat, w_iv):
                n_chk += 1
                req = {"task": "gate0b3_decode", "frozen_state": verified_fs, "y_obs": tp["y_rat"]}
                if decoder_fn is None:
                    w_out = invoke_blind_worker(req)
                    dec = w_out["deterministic_result"]
                    in_sha, out_sha = w_out["input_sha256"], w_out["det_result_sha256"]
                else:
                    dec = decoder_fn(req)
                    in_sha, out_sha = sha256_canonical(req), sha256_canonical(dec)
                adj = verify_and_adjudicate_0b3_branch_response(
                    dec, expected_pid=expected_pid, expected_commit_sha=verified_commit_sha,
                    expected_y_rat_str=tp["y_rat"], sealed_cand_ivs=sealed_cand_ivs,
                    sealed_cand_to_class=sealed_cand_to_class, y_rat=y_rat,
                    true_world_class=w_cls, immediate_hard_stop=immediate_hard_stop,
                )
                branch_digests.append({
                    "world": world_lbl, "y_obs_rat": tp["y_rat"], "input_sha256": in_sha,
                    "output_sha256": out_sha, "budget": dec.get("budget"), "status": dec.get("status"),
                })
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

    branch_digests: List[Dict[str, Any]] = []
    i_pos, n_p = _run_world(world_pos_class, world_pos_allowed_iv, "pos")
    i_neg, n_n = _run_world(world_neg_class, world_neg_allowed_iv, "neg")
    return {
        "I_pos": i_pos, "I_neg": i_neg, "H": min(i_pos, i_neg), "n_pts_pos": n_p, "n_pts_neg": n_n,
        "n_branches_verified": len(branch_digests), "branch_records_sha256": sha256_canonical(branch_digests),
        "remaining_class_count_dist": rem_hist, **totals,
    }


def _eval_0b3_prob_stress_pair_immediate(
    *,
    verified_fs: Dict[str, Any],
    verified_commit_sha: str,
    committed_probe_id: str,
    sealed_cand_ivs: Dict[str, Tuple[Fraction, Fraction]],
    sealed_cand_to_class: Dict[str, str],
    world_pos_class: str,
    world_neg_class: str,
    world_pos_full_iv: Tuple[Fraction, Fraction],
    world_neg_full_iv: Tuple[Fraction, Fraction],
    y_p: Fraction,
    y_n: Fraction,
    worker_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Strictly verifies the POSITIVE branch IMMEDIATELY upon return (raising HardStopError BEFORE
    invoking the negative branch on ANY mismatch!), closing Codex #1 §377.2 #3!
    Separates diagnostic unbounded-noise support exceedance from decoder exactness errors.
    """
    call_w = invoke_blind_worker if worker_fn is None else worker_fn

    # Step 1: Invoke POSITIVE branch and IMMEDIATELY verify before calling negative branch!
    w_p = call_w({"task": "gate0b3_decode", "frozen_state": verified_fs, "y_obs": rat_to_str(y_p)})
    dp = w_p["deterministic_result"]
    adj_p = verify_and_adjudicate_0b3_branch_response(
        dp, expected_pid=committed_probe_id, expected_commit_sha=verified_commit_sha,
        expected_y_rat_str=rat_to_str(y_p), sealed_cand_ivs=sealed_cand_ivs,
        sealed_cand_to_class=sealed_cand_to_class, y_rat=y_p,
        true_world_class=None, immediate_hard_stop=True,
    )

    # Step 2: ONLY AFTER positive branch passes verification, invoke NEGATIVE branch and verify!
    w_n = call_w({"task": "gate0b3_decode", "frozen_state": verified_fs, "y_obs": rat_to_str(y_n)})
    dn = w_n["deterministic_result"]
    adj_n = verify_and_adjudicate_0b3_branch_response(
        dn, expected_pid=committed_probe_id, expected_commit_sha=verified_commit_sha,
        expected_y_rat_str=rat_to_str(y_n), sealed_cand_ivs=sealed_cand_ivs,
        sealed_cand_to_class=sealed_cand_to_class, y_rat=y_n,
        true_world_class=None, immediate_hard_stop=True,
    )

    out_p = not point_in_closed_interval_exact(y_p, world_pos_full_iv)
    out_n = not point_in_closed_interval_exact(y_n, world_neg_full_iv)
    hit_both = int((dp["status"] == "UNIQUE_CLASS" and dp["selected_class"] == world_pos_class) and (dn["status"] == "UNIQUE_CLASS" and dn["selected_class"] == world_neg_class))
    return {
        "exact_both": bool(adj_p["exact_match"] and adj_n["exact_match"]),
        "noise_exceeded_bounded_support": bool(out_p or out_n),
        "both_worlds_hit": hit_both,
        "pos_status": dp["status"], "neg_status": dn["status"],
        "pos_budget": dp.get("budget"), "neg_budget": dn.get("budget"),
        "pos_input_sha256": w_p.get("input_sha256"), "pos_output_sha256": w_p.get("det_result_sha256"),
        "pos_trajectory_digest": dp.get("trajectory_digest"),
        "neg_input_sha256": w_n.get("input_sha256"), "neg_output_sha256": w_n.get("det_result_sha256"),
        "neg_trajectory_digest": dn.get("trajectory_digest"),
    }


def _gen_0b3_dual_world_problem_truth_independent(
    rng: np.random.Generator,
    *,
    hetero: bool,
    stratum: str,
    problem_idx: int,
    attempt_offset: int,
    catalog_size: int = 8,
    max_attempts: int = MAX_ATTEMPTS_PER_PROBLEM_G3,
) -> Tuple[Optional[Dict[str, Any]], int, Dict[str, int], List[Dict[str, Any]]]:
    L = SCALE_L
    P_pre = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    R_pre = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    rej: Dict[str, int] = {}
    events: List[Dict[str, Any]] = []

    for attempt in range(1, max_attempts + 1):
        g_att = attempt_offset + attempt
        h = float(rng.uniform(0.32 * L, 0.62 * L))
        s2 = math.sqrt(2.0)
        pos_pos, pos_neg = np.array([0.0, 0.0, h]), np.array([0.0, 0.0, -h])
        pos_c3, pos_c4 = np.array([h / s2, -h / s2, 0.0]), np.array([-h / s2, h / s2, 0.0])
        pre_query_restraints = [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": h, "tol": float(B_WORK_0B3_RAT)}]
        raw_cands = [("W_POS", pos_pos), ("W_NEG", pos_neg), ("W_C3", pos_c3), ("W_C4", pos_c4)]
        for _, pt in raw_cands:
            if max(restraint_violation(r, P_pre, R_pre, np.eye(3), pt) for r in pre_query_restraints) > FEAS_EPS:
                raise HardStopError("ERR_0B3_CAND_NOT_PREQUERY_COMPAT", {})
        for i in range(4):
            for j in range(i + 1, 4):
                if not poses_disjoint_under_symmetry(np.eye(3), raw_cands[i][1], np.eye(3), raw_cands[j][1], sep_t=DUAL_SEP_T, sep_deg=DUAL_SEP_DEG):
                    raise HardStopError("ERR_0B3_CANDS_NOT_DISJOINT", {"i": i, "j": j})

        perm_c, cls_perm = rng.permutation(4), rng.permutation(4)
        role_to_cid, role_to_cls, cid_to_pos = {}, {}, {}
        compat_candidates = []
        for new_i, old_i in enumerate(perm_c):
            role, pt = raw_cands[int(old_i)]
            cid, ecls = f"cand_{new_i:02d}", f"EC_{int(cls_perm[int(old_i)]):02d}"
            role_to_cid[role], role_to_cls[role], cid_to_pos[cid] = cid, ecls, pt
            compat_candidates.append({"cid": cid, "equiv_class": ecls})
        cand_to_class = {c["cid"]: c["equiv_class"] for c in compat_candidates}

        def _make_probe_record(anchor: np.ndarray, *, shared_shift_for_invariant: bool = False) -> Dict[str, Any]:
            c_ivs_rat, c_ivs_str = {}, {}
            for cid, pt in sorted(cid_to_pos.items()):
                d_rat = float_to_quantized_rat(float(np.linalg.norm(pt - anchor)))
                iv = (max(Fraction(0), d_rat - B_WORK_0B3_RAT), d_rat + B_WORK_0B3_RAT)
                c_ivs_rat[cid], c_ivs_str[cid] = iv, [rat_to_str(iv[0]), rat_to_str(iv[1])]
            w_pos_full, w_neg_full = c_ivs_rat[role_to_cid["W_POS"]], c_ivs_rat[role_to_cid["W_NEG"]]
            if hetero:
                sh = float_to_quantized_rat(float(rng.uniform(-float(DELTA_FWD_0B3_RAT), float(DELTA_FWD_0B3_RAT))))
                sh_p = sh
                sh_n = sh if shared_shift_for_invariant else float_to_quantized_rat(float(rng.uniform(-float(DELTA_FWD_0B3_RAT), float(DELTA_FWD_0B3_RAT))))
                dp_nom, dn_nom = float_to_quantized_rat(float(np.linalg.norm(pos_pos - anchor))), float_to_quantized_rat(float(np.linalg.norm(pos_neg - anchor)))
                w_pos_het = (max(Fraction(0), dp_nom + sh_p - B_MEAS_HETERO_0B3_RAT), max(Fraction(0), dp_nom + sh_p) + B_MEAS_HETERO_0B3_RAT)
                w_neg_het = (max(Fraction(0), dn_nom + sh_n - B_MEAS_HETERO_0B3_RAT), max(Fraction(0), dn_nom + sh_n) + B_MEAS_HETERO_0B3_RAT)
                if not (w_pos_het[0] >= w_pos_full[0] and w_pos_het[1] <= w_pos_full[1] and w_neg_het[0] >= w_neg_full[0] and w_neg_het[1] <= w_neg_full[1]):
                    raise HardStopError("ERR_0B3_HETERO_NOT_SUBSET_OF_FULL", {})
            else:
                w_pos_het, w_neg_het = w_pos_full, w_neg_full
            chk_full = exact_universal_robust_check_for_probe(c_ivs_rat, cand_to_class, role_to_cls["W_POS"], role_to_cls["W_NEG"], w_pos_full, w_neg_full)
            chk_het = exact_universal_robust_check_for_probe(c_ivs_rat, cand_to_class, role_to_cls["W_POS"], role_to_cls["W_NEG"], w_pos_het, w_neg_het)
            blind_m = worst_case_surviving_classes_blind_exact(c_ivs_rat, cand_to_class)
            return {
                "anchor": anchor.tolist(), "unit_cost": 1.0, "cand_intervals_rat": c_ivs_rat, "cand_intervals_str": c_ivs_str,
                "world_pos_full_iv": w_pos_full, "world_neg_full_iv": w_neg_full, "world_pos_het_iv": w_pos_het, "world_neg_het_iv": w_neg_het,
                "ideal_H_full": chk_full["H"], "ideal_H_het_sub": chk_het["H"], "blind_w_max": blind_m["w_max"],
            }

        ctrl_zero = _make_probe_record(np.array([L, L, 0.0]), shared_shift_for_invariant=True)
        ctrl_repeat = _make_probe_record(np.array([0.0, 0.0, 0.0]), shared_shift_for_invariant=True)
        if not (ctrl_zero["world_pos_full_iv"] == ctrl_zero["world_neg_full_iv"] and ctrl_zero["world_pos_het_iv"] == ctrl_zero["world_neg_het_iv"] and ctrl_repeat["world_pos_full_iv"] == ctrl_repeat["world_neg_full_iv"] and ctrl_repeat["world_pos_het_iv"] == ctrl_repeat["world_neg_het_iv"] and ctrl_zero["ideal_H_full"] == 0 and ctrl_repeat["ideal_H_full"] == 0):
            raise HardStopError("ERR_0B3_EXT_CTRL_SUPPORT_MISMATCH", {})

        cat_recs, seen_sigs, dup_found = [], set(), False
        for _ in range(catalog_size):
            if stratum == "pi1_sanity":
                uz = (1.0 if rng.random() < 0.5 else -1.0) * float(rng.uniform(0.90, 0.99))
                r_xy = math.sqrt(max(0.0, 1.0 - uz * uz))
                az = float(rng.uniform(0.0, 2.0 * math.pi))
                u_dir = np.array([r_xy * math.cos(az), r_xy * math.sin(az), uz])
            else:
                u_dir = rng.normal(size=3); u_dir /= float(np.linalg.norm(u_dir))
            rec = _make_probe_record(float(rng.uniform(0.6 * L, 1.3 * L)) * u_dir)
            sig = tuple(rec["cand_intervals_str"][c["cid"]][0] for c in compat_candidates)
            if sig in seen_sigs:
                dup_found = True; break
            seen_sigs.add(sig); cat_recs.append(rec)
        if dup_found:
            rej["DUPLICATE_PROBE_IN_CATALOG"] = rej.get("DUPLICATE_PROBE_IN_CATALOG", 0) + 1
            events.append({"attempt_idx": g_att, "problem_idx": problem_idx, "outcome": "REJECTED", "reason": "DUPLICATE_PROBE_IN_CATALOG"})
            continue

        n_solv = sum(r["ideal_H_full"] for r in cat_recs)
        p_i = n_solv / float(catalog_size)
        min_w_max = min(r["blind_w_max"] for r in cat_recs)
        if stratum == "pi1_sanity":
            if n_solv != catalog_size:
                rej["PI_NOT_1"] = rej.get("PI_NOT_1", 0) + 1
                events.append({"attempt_idx": g_att, "problem_idx": problem_idx, "outcome": "REJECTED", "reason": "PI_NOT_1"})
                continue
        else:
            if p_i < 0.25:
                rej["PI_TOO_LOW"] = rej.get("PI_TOO_LOW", 0) + 1
                events.append({"attempt_idx": g_att, "problem_idx": problem_idx, "outcome": "REJECTED", "reason": "PI_TOO_LOW"})
                continue
            if p_i > 0.75:
                rej["PI_TOO_HIGH"] = rej.get("PI_TOO_HIGH", 0) + 1
                events.append({"attempt_idx": g_att, "problem_idx": problem_idx, "outcome": "REJECTED", "reason": "PI_TOO_HIGH"})
                continue
            if min_w_max > 1:
                rej["NO_FULL_CLASS_RESOLVING_PROBE"] = rej.get("NO_FULL_CLASS_RESOLVING_PROBE", 0) + 1
                events.append({"attempt_idx": g_att, "problem_idx": problem_idx, "outcome": "REJECTED", "reason": "NO_FULL_CLASS_RESOLVING_PROBE"})
                continue

        events.append({"attempt_idx": g_att, "problem_idx": problem_idx, "outcome": "ACCEPTED", "reason": None})
        prio_perm, id_perm = rng.permutation(catalog_size), rng.permutation(catalog_size)
        blind_catalog, sealed_catalog = [], {}
        for new_i, old_i in enumerate(id_perm):
            pid = f"probe_{new_i:02d}"
            rec = cat_recs[int(old_i)]
            blind_catalog.append({"probe_id": pid, "priority_rank": int(prio_perm[int(old_i)]), "cand_intervals": rec["cand_intervals_str"]})
            sealed_catalog[pid] = rec
        return {
            "compat_candidates": compat_candidates, "cand_to_class": cand_to_class,
            "blind_catalog": blind_catalog, "sealed_catalog": sealed_catalog,
            "ctrl_zero": ctrl_zero, "ctrl_repeat": ctrl_repeat,
            "world_pos_class": role_to_cls["W_POS"], "world_neg_class": role_to_cls["W_NEG"],
            "dual_world_sep_t": float(2.0 * h), "n_solving": n_solv, "p_i": p_i, "pre_query_all_compat": True,
        }, attempt, rej, events

    return None, max_attempts, rej, events


def adjudicate_gate0b3_book_stats(
    n_prob: int, sum_H_active: int, sum_H_zero: int, sum_H_repeat: int,
    sum_E_H_rand_emp: float, sum_p_i: float, pi_min: float, pi_max: float,
    hard_stop_totals: Dict[str, int], all_verifier_exact: bool, per_problem_rand_matches_pi: bool,
    *, is_analytical: bool = False, is_pi1: bool = False,
) -> Dict[str, Any]:
    net_zero, net_repeat = float(sum_H_active - sum_H_zero), float(sum_H_active - sum_H_repeat)
    net_rand_emp, net_vs_pi = float(sum_H_active) - sum_E_H_rand_emp, float(sum_H_active) - sum_p_i
    zero_hard_stops = (
        all_verifier_exact and per_problem_rand_matches_pi
        and all(hard_stop_totals[k] == 0 for k in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class"))
    )
    if is_pi1:
        passed = zero_hard_stops and sum_H_active == n_prob and abs(sum_p_i - float(n_prob)) < 1e-12 and abs(sum_E_H_rand_emp - sum_p_i) < 1e-12 and sum_H_zero == 0 and sum_H_repeat == 0
    elif is_analytical:
        passed = zero_hard_stops and sum_H_active == n_prob and (0.25 * n_prob <= sum_p_i <= 0.75 * n_prob) and abs(sum_E_H_rand_emp - sum_p_i) < 1e-12
    else:
        passed = zero_hard_stops and (0.25 * n_prob <= sum_p_i <= 0.75 * n_prob) and (0.25 <= pi_min and pi_max <= 0.75) and abs(sum_E_H_rand_emp - sum_p_i) < 1e-12 and sum_H_active >= 16 and net_zero >= 4.0 and net_repeat >= 4.0 and net_rand_emp >= 4.0 and net_vs_pi >= 4.0
    return {"passed": passed, "zero_hard_stops": zero_hard_stops, "per_problem_rand_matches_pi": per_problem_rand_matches_pi, "net_vs_zero": net_zero, "net_vs_repeat": net_repeat, "net_vs_rand_empirical": net_rand_emp, "net_vs_sum_p_i": net_vs_pi}


def run_gate0b3(
    ns: str,
    *,
    partial_progress: Optional[Dict[str, Any]] = None,
    _worker_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    inject_prob_stress_pos_fault: bool = False,
) -> Dict[str, Any]:
    call_w = invoke_blind_worker if _worker_fn is None else _worker_fn
    dec_override = (lambda req: call_w(req)["deterministic_result"]) if _worker_fn is not None else None

    def _merge_hist(dst: Dict[str, int], src: Dict[str, int]) -> None:
        for k, v in src.items():
            dst[k] = dst.get(k, 0) + v

    def _run_book(book_tag: str, n_prob: int, hetero: bool, stratum: str, *, is_analytical: bool = False, is_pi1: bool = False) -> Dict[str, Any]:
        sum_H_active = sum_I_pos = sum_I_neg = sum_H_zero = sum_H_repeat = 0
        sum_E_H_rand_emp = sum_p_i = 0.0
        sum_H_het_sub = 0
        total_attempts = 0
        rej_all: Dict[str, int] = {}
        events_all: List[Dict[str, Any]] = []
        cap_exhausted = False
        per_prob_rand_eq = True
        pi_list, seps, prob_records = [], [], []
        arm_totals = {
            arm: {"wrong_unique": 0, "true_eliminated": 0, "empty_accepted": 0, "single_class_abstained": 0, "multi_class_unique": 0, "dropped_compatible_class": 0, "abstentions": 0, "remaining_class_count_dist": {}, "all_verifier_exact": True}
            for arm in ("active", "ctrl_zero", "ctrl_repeat", "ctrl_rand_all_probes")
        }

        for idx in range(n_prob):
            rng = np.random.default_rng(derive_seed(ns, "0b3", book_tag, idx))
            prob, att, rej, evs = _gen_0b3_dual_world_problem_truth_independent(rng, hetero=hetero, stratum=stratum, problem_idx=idx, attempt_offset=total_attempts, catalog_size=8)
            total_attempts += att
            events_all.extend(evs)
            for rk, rv in rej.items():
                rej_all[rk] = rej_all.get(rk, 0) + rv
            if prob is None:
                cap_exhausted = True
                break

            pi_list.append(prob["p_i"]); seps.append(prob["dual_world_sep_t"]); sum_p_i += prob["p_i"]

            com_w = call_w(_serialize_0b3_commit_blind(prob))
            com = com_w["deterministic_result"]
            # STRICT INDEPENDENT COMMITMENT + OPTIMAL SELECTION RECONSTRUCTION (immediate HardStop on any tamper!)
            v_com = verify_0b3_commitment_strict(com, compat_candidates=prob["compat_candidates"], sealed_catalog=prob["sealed_catalog"], blind_catalog=prob["blind_catalog"])
            d_star, fs_act, sha_act = v_com["committed_probe_id"], v_com["frozen_state"], v_com["commit_sha256"]
            rec_star = prob["sealed_catalog"][d_star]

            ev_act = _eval_0b3_probe_via_isolated_worker_branches(
                fs_act, sha_act, rec_star["cand_intervals_rat"], prob["cand_to_class"],
                prob["world_pos_class"], prob["world_neg_class"], rec_star["world_pos_full_iv"], rec_star["world_neg_full_iv"],
                decoder_fn=dec_override, immediate_hard_stop=True,
            )
            sum_H_active += ev_act["H"]; sum_I_pos += ev_act["I_pos"]; sum_I_neg += ev_act["I_neg"]; sum_H_het_sub += rec_star["ideal_H_het_sub"]
            for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class", "abstentions"):
                arm_totals["active"][k_cnt] += ev_act[k_cnt]
            _merge_hist(arm_totals["active"]["remaining_class_count_dist"], ev_act["remaining_class_count_dist"])

            ext_ev = {}
            for ctrl_key in ("ctrl_zero", "ctrl_repeat"):
                crec = prob[ctrl_key]
                fs_c = {"committed_probe_id": "probe_00", "compat_candidates": sorted(prob["compat_candidates"], key=lambda x: x["cid"]), "cand_intervals": crec["cand_intervals_str"]}
                ev_c = _eval_0b3_probe_via_isolated_worker_branches(
                    fs_c, sha256_canonical(fs_c), crec["cand_intervals_rat"], prob["cand_to_class"],
                    prob["world_pos_class"], prob["world_neg_class"], crec["world_pos_full_iv"], crec["world_neg_full_iv"],
                    decoder_fn=dec_override, immediate_hard_stop=True,
                )
                ext_ev[ctrl_key] = ev_c
                for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class", "abstentions"):
                    arm_totals[ctrl_key][k_cnt] += ev_c[k_cnt]
                _merge_hist(arm_totals[ctrl_key]["remaining_class_count_dist"], ev_c["remaining_class_count_dist"])
            sum_H_zero += ext_ev["ctrl_zero"]["H"]; sum_H_repeat += ext_ev["ctrl_repeat"]["H"]

            rand_H_sum = 0
            rand_branch_shas: List[str] = []
            rand_branches_verified = 0
            for item in prob["blind_catalog"]:
                pid_r = item["probe_id"]
                rrec = prob["sealed_catalog"][pid_r]
                fs_r = {"committed_probe_id": pid_r, "compat_candidates": sorted(prob["compat_candidates"], key=lambda x: x["cid"]), "cand_intervals": rrec["cand_intervals_str"]}
                ev_r = _eval_0b3_probe_via_isolated_worker_branches(
                    fs_r, sha256_canonical(fs_r), rrec["cand_intervals_rat"], prob["cand_to_class"],
                    prob["world_pos_class"], prob["world_neg_class"], rrec["world_pos_full_iv"], rrec["world_neg_full_iv"],
                    decoder_fn=dec_override, immediate_hard_stop=True,
                )
                rand_H_sum += ev_r["H"]
                rand_branch_shas.append(ev_r["branch_records_sha256"])
                rand_branches_verified += ev_r["n_branches_verified"]
                for k_cnt in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class", "abstentions"):
                    arm_totals["ctrl_rand_all_probes"][k_cnt] += ev_r[k_cnt]
                _merge_hist(arm_totals["ctrl_rand_all_probes"]["remaining_class_count_dist"], ev_r["remaining_class_count_dist"])

            e_rand_i = rand_H_sum / float(len(prob["blind_catalog"]))
            if abs(e_rand_i - prob["p_i"]) >= 1e-12:
                per_prob_rand_eq = False
            sum_E_H_rand_emp += e_rand_i

            decode_branch_records_sha = sha256_canonical({
                "active": ev_act["branch_records_sha256"],
                "ctrl_zero": ext_ev["ctrl_zero"]["branch_records_sha256"],
                "ctrl_repeat": ext_ev["ctrl_repeat"]["branch_records_sha256"],
                "ctrl_rand_all_probes": rand_branch_shas,
            })
            prob_records.append({
                "idx": idx, "attempts": att, "dual_world_sep_t": round(prob["dual_world_sep_t"], 6), "pre_query_all_compat": True,
                "n_solving_full_I": prob["n_solving"], "p_i": prob["p_i"], "E_H_ctrl_rand_empirical": e_rand_i,
                "per_problem_rand_matches_pi": (abs(e_rand_i - prob["p_i"]) < 1e-12),
                "committed_probe_id": d_star, "commit_sha256": sha_act, "commit_budget": com.get("budget"),
                "commit_input_sha256": com_w["input_sha256"], "commit_output_sha256": com_w["det_result_sha256"], "commit_trajectory_digest": com["trajectory_digest"],
                "decode_branches_verified_count": ev_act["n_branches_verified"] + ext_ev["ctrl_zero"]["n_branches_verified"] + ext_ev["ctrl_repeat"]["n_branches_verified"] + rand_branches_verified,
                "decode_branch_records_sha256": decode_branch_records_sha,
                "I_pos": ev_act["I_pos"], "I_neg": ev_act["I_neg"], "H_active": ev_act["H"],
                "H_ctrl_zero": ext_ev["ctrl_zero"]["H"], "H_ctrl_repeat": ext_ev["ctrl_repeat"]["H"],
                "secondary_hetero_subinterval_H": rec_star["ideal_H_het_sub"],
            })

        combined_hs = {k: sum(arm_totals[a][k] for a in arm_totals) for k in ("wrong_unique", "true_eliminated", "empty_accepted", "single_class_abstained", "multi_class_unique", "dropped_compatible_class")}
        adj = adjudicate_gate0b3_book_stats(
            n_prob=n_prob, sum_H_active=sum_H_active, sum_H_zero=sum_H_zero, sum_H_repeat=sum_H_repeat,
            sum_E_H_rand_emp=sum_E_H_rand_emp, sum_p_i=sum_p_i,
            pi_min=(min(pi_list) if pi_list else 0.0), pi_max=(max(pi_list) if pi_list else 0.0),
            hard_stop_totals=combined_hs, all_verifier_exact=True, per_problem_rand_matches_pi=per_prob_rand_eq,
            is_analytical=is_analytical, is_pi1=is_pi1,
        )
        return {
            "n_planned": n_prob, "n_accepted": len(prob_records), "effective_denominator": n_prob,
            "generation_log": {"attempted": total_attempts, "accepted": len(prob_records), "rejected_total": total_attempts - len(prob_records), "rejection_reasons": rej_all, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G3, "cap_exhausted": cap_exhausted, "attempt_events": events_all},
            "min_dual_world_sep_t": round(min(seps), 6) if seps else None,
            "sum_H_active": sum_H_active, "per_problem_worst_world_rate": sum_H_active / float(n_prob),
            "fixed_label_sum_I_pos": sum_I_pos, "fixed_label_sum_I_neg": sum_I_neg,
            "equiprobable_2world_mean": (sum_I_pos + sum_I_neg) / float(2 * n_prob),
            "fixed_label_arm_min_rate": min(sum_I_pos, sum_I_neg) / float(n_prob),
            "sum_H_ctrl_zero": sum_H_zero, "sum_H_ctrl_repeat": sum_H_repeat,
            "sum_E_H_ctrl_rand_empirical": sum_E_H_rand_emp, "sum_p_i": sum_p_i,
            "pi_min": min(pi_list) if pi_list else None, "pi_max": max(pi_list) if pi_list else None,
            "secondary_hetero_subinterval_sum_H": sum_H_het_sub,
            "adjudication": adj, "per_arm_audit": arm_totals, "combined_hard_stop_totals": combined_hs,
            "pass": (not cap_exhausted) and (len(prob_records) == n_prob) and adj["passed"],
            "problems": prob_records,
        }

    b_ana = _run_book("analytical_20_v3", 20, hetero=False, stratum="main_pi_quarter_to_3quarter", is_analytical=True)
    if partial_progress is not None:
        partial_progress["gate_0b3_partial"] = {"analytical_20": b_ana}
    b_main = _run_book("main_hetero_20_v3", 20, hetero=True, stratum="main_pi_quarter_to_3quarter")
    if partial_progress is not None:
        partial_progress["gate_0b3_partial"]["main_hetero_20"] = b_main
    b_pi1 = _run_book("pi1_sanity_6_v3", 6, hetero=False, stratum="pi1_sanity", is_pi1=True)
    if partial_progress is not None:
        partial_progress["gate_0b3_partial"]["pi1_sanity_6"] = b_pi1

    # 4a, 4b, 4c (all with immediate_hard_stop=True AND explicit per-case status records!)
    ce_4a_ok = 0
    ce_4a_cases = []
    for idx in range(6):
        lo_r, hi_r = Fraction(2 + idx, 1), Fraction(4 + idx, 1)
        ivs_r = {"cand_00": (lo_r, hi_r), "cand_01": (lo_r, hi_r)}
        c2c = {"cand_00": "EC_00", "cand_01": "EC_01"}
        fs_4a = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in ivs_r.items()}}
        sha_4a = sha256_canonical(fs_4a)
        tps_4a = enumerate_interval_partition_exact(list(ivs_r.values()))
        statuses_4a = []
        for tp in tps_4a:
            dec = call_w({"task": "gate0b3_decode", "frozen_state": fs_4a, "y_obs": tp["y_rat"]})["deterministic_result"]
            verify_and_adjudicate_0b3_branch_response(dec, expected_pid="probe_00", expected_commit_sha=sha_4a, expected_y_rat_str=tp["y_rat"], sealed_cand_ivs=ivs_r, sealed_cand_to_class=c2c, y_rat=tp["y"], true_world_class=None, immediate_hard_stop=True)
            statuses_4a.append(dec["status"])
            if dec["status"] != "AMBIGUOUS_MULTI_CLASS":
                raise HardStopError("ERR_0B3_4A_NOT_AMBIGUOUS", {"idx": idx, "status": dec["status"]})
        ce_4a_ok += 1
        ce_4a_cases.append({"case_id": f"case_{idx}", "expected": "AMBIGUOUS_MULTI_CLASS", "observed_statuses": sorted(set(statuses_4a)), "n_partition_pts_checked_via_worker": len(tps_4a), "pass": True})
    subbook_4a_dict = {"n_planned": 6, "n_exact_ambiguous_pass": ce_4a_ok, "false_unique_outputs": 0, "cases": ce_4a_cases, "pass": ce_4a_ok == 6}
    if partial_progress is not None:
        partial_progress.setdefault("gate_0b3_partial", {})["subbook_4a_everywhere_indist"] = subbook_4a_dict

    cases_4b = [
        ("case_0", {"cand_00": "EC_00", "cand_01": "EC_01"}, {"cand_00": ("0", "2"), "cand_01": ("1", "3")}, ("0", "2"), ("1", "3")),
        ("case_1", {"cand_00": "EC_00", "cand_01": "EC_01"}, {"cand_00": ("3/2", "7/2"), "cand_01": ("2", "4")}, ("3/2", "7/2"), ("2", "4")),
        ("case_2", {"cand_00": "EC_00", "cand_01": "EC_01"}, {"cand_00": ("0", "2"), "cand_01": ("2", "4")}, ("0", "2"), ("2", "4")),
        ("case_3", {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}, {"cand_00": ("0", "1"), "cand_01": ("3", "4"), "cand_02": ("1", "2")}, ("0", "1"), ("3", "4")),
        ("case_4", {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}, {"cand_00": ("95/100", "105/100"), "cand_01": ("295/100", "305/100"), "cand_02": ("85/100", "95/100")}, ("95/100", "105/100"), ("295/100", "305/100")),
        ("case_5", {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}, {"cand_00": ("2", "3"), "cand_01": ("5", "6"), "cand_02": ("3", "4")}, ("2", "3"), ("5", "6")),
    ]
    res_4b_cases = {}
    b_4b_pass = True
    for cname, c2cls, ivs_raw, wp_raw, wn_raw in cases_4b:
        ivs_rat = {k: parse_rat_interval(v) for k, v in ivs_raw.items()}
        fs_b = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(c2cls.items())], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in sorted(ivs_rat.items())}}
        sha_b = sha256_canonical(fs_b)
        all_tps = enumerate_interval_partition_exact(list(ivs_rat.values()))
        nu = na = ni = 0
        for tp in all_tps:
            dec = call_w({"task": "gate0b3_decode", "frozen_state": fs_b, "y_obs": tp["y_rat"]})["deterministic_result"]
            verify_and_adjudicate_0b3_branch_response(dec, expected_pid="probe_00", expected_commit_sha=sha_b, expected_y_rat_str=tp["y_rat"], sealed_cand_ivs=ivs_rat, sealed_cand_to_class=c2cls, y_rat=tp["y"], true_world_class=None, immediate_hard_stop=True)
            if dec["status"] == "UNIQUE_CLASS": nu += 1
            elif dec["status"] == "AMBIGUOUS_MULTI_CLASS": na += 1
            else: ni += 1
        u_chk = exact_universal_robust_check_for_probe(ivs_rat, c2cls, "EC_00", "EC_01", parse_rat_interval(wp_raw), parse_rat_interval(wn_raw))
        ok_case = (na >= 1) and (nu >= 1) and (u_chk["H"] == 0)
        b_4b_pass = b_4b_pass and ok_case
        res_4b_cases[cname] = {
            "expected_behavior": "MIXED_UNIQUE_AND_AMBIGUOUS_WITH_UNIVERSAL_H_ZERO",
            "n_partition_pts_checked_via_worker": len(all_tps),
            "n_unique_pts": nu, "n_ambiguous_pts": na, "n_infeasible_pts": ni,
            "universal_H": u_chk["H"], "pass": ok_case,
        }
    subbook_4b_dict = {"n_planned": len(cases_4b), "cases": res_4b_cases, "pass": b_4b_pass}
    if partial_progress is not None:
        partial_progress.setdefault("gate_0b3_partial", {})["subbook_4b_partial_overlap_and_touch"] = subbook_4b_dict

    ce_4c_ok = 0
    ce_4c_cases = []
    for idx in range(6):
        ivs_r = {"cand_00": (Fraction(1 + idx, 1), Fraction(2 + idx, 1)), "cand_01": (Fraction(5 + idx, 1), Fraction(6 + idx, 1))}
        c2c = {"cand_00": "EC_00", "cand_01": "EC_01"}
        fs_4c = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in ivs_r.items()}}
        y_empty = Fraction(7 + 2 * idx, 2)
        dec = call_w({"task": "gate0b3_decode", "frozen_state": fs_4c, "y_obs": rat_to_str(y_empty)})["deterministic_result"]
        verify_and_adjudicate_0b3_branch_response(dec, expected_pid="probe_00", expected_commit_sha=sha256_canonical(fs_4c), expected_y_rat_str=rat_to_str(y_empty), sealed_cand_ivs=ivs_r, sealed_cand_to_class=c2c, y_rat=y_empty, true_world_class=None, immediate_hard_stop=True)
        ce_4c_ok += 1
        ce_4c_cases.append({"case_id": f"case_{idx}", "y_obs_rat": rat_to_str(y_empty), "expected": "REFUSED_INFEASIBLE", "status": dec["status"], "pass": (dec["status"] == "REFUSED_INFEASIBLE")})
    subbook_4c_dict = {"n_planned": 6, "n_exact_refused_pass": ce_4c_ok, "catalog_pi_applicable": False, "catalog_pi_note": "SINGLE_EMPTY_INTERSECTION_DOES_NOT_IMPLY_CATALOG_PI_ZERO", "cases": ce_4c_cases, "pass": ce_4c_ok == 6}
    if partial_progress is not None:
        partial_progress.setdefault("gate_0b3_partial", {})["subbook_4c_empty_intersection"] = subbook_4c_dict

    # 5. Unbounded-noise probabilistic stress book (20 problems, FULL denominator, IMMEDIATE branch verify + live partial prefix!)
    ps_records, ps_events, ps_rej = [], [], {}
    ps_attempts = 0
    ps_cap_exhausted = False
    ps_both_hits = ps_noise_exceeded_support = ps_decoder_err = 0
    for idx in range(20):
        rng = np.random.default_rng(derive_seed(ns, "0b3", "prob_stress_v3", idx))
        prob, att, rej, evs = _gen_0b3_dual_world_problem_truth_independent(rng, hetero=False, stratum="prob_stress", problem_idx=idx, attempt_offset=ps_attempts, catalog_size=8)
        ps_attempts += att; ps_events.extend(evs)
        for rk, rv in rej.items(): ps_rej[rk] = ps_rej.get(rk, 0) + rv
        if partial_progress is not None:
            n_acc_so_far = sum(1 for r in ps_records if r.get("status") != "GEN_CAP_EXHAUSTED") + (1 if prob is not None else 0)
            partial_progress.setdefault("gate_0b3_partial", {})["unbounded_noise_prob_stress_partial"] = {
                "n_planned": 20, "n_completed_problems": len(ps_records),
                "generation_log": {"attempted": ps_attempts, "accepted": n_acc_so_far, "rejected_total": ps_attempts - n_acc_so_far, "rejection_reasons": dict(ps_rej), "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G3, "cap_exhausted": ps_cap_exhausted, "attempt_events": list(ps_events)},
                "completed_problems_prefix": list(ps_records),
            }
        if prob is None:
            ps_cap_exhausted = True
            ps_records.append({"idx": idx, "status": "GEN_CAP_EXHAUSTED", "both_worlds_hit": 0})
            continue
        com_w = call_w(_serialize_0b3_commit_blind(prob))
        com = com_w["deterministic_result"]
        v_com = verify_0b3_commitment_strict(com, compat_candidates=prob["compat_candidates"], sealed_catalog=prob["sealed_catalog"], blind_catalog=prob["blind_catalog"])
        fs, sha_c = v_com["frozen_state"], v_com["commit_sha256"]
        rec = prob["sealed_catalog"][v_com["committed_probe_id"]]
        mid_p = float((rec["world_pos_full_iv"][0] + rec["world_pos_full_iv"][1]) / 2)
        mid_n = float((rec["world_neg_full_iv"][0] + rec["world_neg_full_iv"][1]) / 2)
        y_p = float_to_quantized_rat(max(0.0, mid_p + float(rng.normal(0.0, 0.04 * SCALE_L))))
        y_n = float_to_quantized_rat(max(0.0, mid_n + float(rng.normal(0.0, 0.04 * SCALE_L))))
        ps_worker_here = call_w
        if inject_prob_stress_pos_fault and idx == 0:
            def _forged_pos_once(req: Dict[str, Any]) -> Dict[str, Any]:
                out_w = call_w(req)
                d_bad = dict(out_w["deterministic_result"], y_obs_rat="-999/1")
                return {**out_w, "deterministic_result": d_bad}
            ps_worker_here = _forged_pos_once
        ps_ev = _eval_0b3_prob_stress_pair_immediate(
            verified_fs=fs, verified_commit_sha=sha_c, committed_probe_id=v_com["committed_probe_id"],
            sealed_cand_ivs=rec["cand_intervals_rat"], sealed_cand_to_class=prob["cand_to_class"],
            world_pos_class=prob["world_pos_class"], world_neg_class=prob["world_neg_class"],
            world_pos_full_iv=rec["world_pos_full_iv"], world_neg_full_iv=rec["world_neg_full_iv"],
            y_p=y_p, y_n=y_n, worker_fn=ps_worker_here,
        )
        if not ps_ev["exact_both"]:
            ps_decoder_err += 1
        if ps_ev["noise_exceeded_bounded_support"]:
            ps_noise_exceeded_support += 1
        ps_both_hits += ps_ev["both_worlds_hit"]
        ps_records.append({
            "idx": idx, "attempts": att,
            "committed_probe_id": v_com["committed_probe_id"], "commit_sha256": sha_c,
            "commit_budget": com.get("budget"), "commit_input_sha256": com_w["input_sha256"],
            "commit_output_sha256": com_w["det_result_sha256"], "commit_trajectory_digest": com["trajectory_digest"],
            "y_pos_rat": rat_to_str(y_p), "y_neg_rat": rat_to_str(y_n),
            "noise_exceeded_bounded_support": ps_ev["noise_exceeded_bounded_support"],
            "pos_status": ps_ev["pos_status"], "neg_status": ps_ev["neg_status"],
            "pos_budget": ps_ev["pos_budget"], "neg_budget": ps_ev["neg_budget"],
            "pos_input_sha256": ps_ev["pos_input_sha256"], "pos_output_sha256": ps_ev["pos_output_sha256"],
            "pos_trajectory_digest": ps_ev["pos_trajectory_digest"],
            "neg_input_sha256": ps_ev["neg_input_sha256"], "neg_output_sha256": ps_ev["neg_output_sha256"],
            "neg_trajectory_digest": ps_ev["neg_trajectory_digest"],
            "both_worlds_hit": ps_ev["both_worlds_hit"],
        })

    # 6. Verifier negative self-tests (rogue forgery + selective abstention)
    rogue_ivs = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(3), Fraction(4)), "cand_02": (Fraction(1), Fraction(2))}
    rogue_c2c = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}
    rogue_fs = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(rogue_c2c.items())], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in sorted(rogue_ivs.items())}}
    rogue_sha = sha256_canonical(rogue_fs)

    def _rogue_dec(req: Dict[str, Any]) -> Dict[str, Any]:
        y = to_fraction(req["y_obs"])
        if y == Fraction(1):
            return {"status": "UNIQUE_CLASS", "selected_class": "EC_00", "compatible_classes": ["EC_00"], "committed_probe_id": "probe_00", "commit_sha256": rogue_sha, "y_obs_rat": rat_to_str(y)}
        cc = _independent_verifier_compat_classes(rogue_ivs, rogue_c2c, y)
        d = exact_decoder_decision(cc); d["committed_probe_id"] = "probe_00"; d["commit_sha256"] = rogue_sha; d["y_obs_rat"] = rat_to_str(y)
        return d

    rogue_ev = _eval_0b3_probe_via_isolated_worker_branches(rogue_fs, rogue_sha, rogue_ivs, rogue_c2c, "EC_00", "EC_01", (Fraction(0), Fraction(1)), (Fraction(3), Fraction(4)), decoder_fn=_rogue_dec, immediate_hard_stop=False)
    rogue_caught = (not rogue_ev["verifier_exact_match"]) and (rogue_ev["H"] == 0) and (rogue_ev["multi_class_unique"] >= 1) and (rogue_ev["dropped_compatible_class"] >= 1)

    ag_hs = {"wrong_unique": 0, "true_eliminated": 0, "empty_accepted": 0, "single_class_abstained": 0, "multi_class_unique": 0, "dropped_compatible_class": 0}
    ag_exact = True
    ag_rand_g = 0.0
    solv_iv, nonsolv_iv = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(4), Fraction(5))}, {"cand_00": (Fraction(0), Fraction(2)), "cand_01": (Fraction(1), Fraction(3))}
    ag_c2c = {"cand_00": "EC_00", "cand_01": "EC_01"}
    ag_cands = [{"cid": "cand_00", "equiv_class": "EC_00"}, {"cid": "cand_01", "equiv_class": "EC_01"}]
    for idx_ag in range(20):
        chosen_slot = 0 if idx_ag < 16 else 3
        for slot in range(4):
            ivs_s = solv_iv if slot < 3 else nonsolv_iv
            fs_s = {"committed_probe_id": f"probe_{slot:02d}", "compat_candidates": ag_cands, "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in ivs_s.items()}}
            fsha = sha256_canonical(fs_s)

            def _g_dec(req: Dict[str, Any], _s: int = slot, _c: int = chosen_slot, _ivs: Any = ivs_s, _f: str = fsha) -> Dict[str, Any]:
                y = to_fraction(req["y_obs"])
                cc = _independent_verifier_compat_classes(_ivs, ag_c2c, y)
                if _s != _c:
                    return {"status": "AMBIGUOUS_MULTI_CLASS", "selected_class": None, "compatible_classes": cc, "committed_probe_id": f"probe_{_s:02d}", "commit_sha256": _f, "y_obs_rat": rat_to_str(y)}
                d = exact_decoder_decision(cc); d["committed_probe_id"] = f"probe_{_s:02d}"; d["commit_sha256"] = _f; d["y_obs_rat"] = rat_to_str(y)
                return d

            ev_g = _eval_0b3_probe_via_isolated_worker_branches(fs_s, fsha, ivs_s, ag_c2c, "EC_00", "EC_01", ivs_s["cand_00"], ivs_s["cand_01"], decoder_fn=_g_dec, immediate_hard_stop=False)
            ag_rand_g += ev_g["H"] / 4.0
            if not ev_g["verifier_exact_match"]: ag_exact = False
            for k in ag_hs: ag_hs[k] += ev_g[k]

    adj_g = adjudicate_gate0b3_book_stats(20, 16, 0, 0, ag_rand_g, 15.0, 0.75, 0.75, ag_hs, ag_exact, False)
    adj_w = adjudicate_gate0b3_book_stats(20, 16, 0, 0, 15.0, 15.0, 0.75, 0.75, {k: 0 for k in ag_hs}, True, True)
    anti_gaming_pass = (not adj_g["passed"]) and (ag_hs["single_class_abstained"] > 0) and (not adj_w["passed"]) and (adj_w["net_vs_sum_p_i"] == 1.0) and rogue_caught

    g3_pass = b_ana["pass"] and b_main["pass"] and b_pi1["pass"] and (ce_4a_ok == 6) and b_4b_pass and (ce_4c_ok == 6) and (not ps_cap_exhausted) and (ps_decoder_err == 0) and anti_gaming_pass
    return {
        "analytical_20": b_ana, "main_hetero_20": b_main, "pi1_sanity_6": b_pi1,
        "subbook_4a_everywhere_indist": subbook_4a_dict,
        "subbook_4b_partial_overlap_and_touch": subbook_4b_dict,
        "subbook_4c_empty_intersection": subbook_4c_dict,
        "unbounded_noise_prob_stress_secondary_only": {
            "n_planned": 20, "n_accepted": sum(1 for r in ps_records if r.get("status") != "GEN_CAP_EXHAUSTED"), "effective_denominator": 20,
            "generation_log": {"attempted": ps_attempts, "accepted": sum(1 for r in ps_records if r.get("status") != "GEN_CAP_EXHAUSTED"), "rejected_total": ps_attempts - sum(1 for r in ps_records if r.get("status") != "GEN_CAP_EXHAUSTED"), "rejection_reasons": ps_rej, "max_attempts_per_problem": MAX_ATTEMPTS_PER_PROBLEM_G3, "cap_exhausted": ps_cap_exhausted, "attempt_events": ps_events},
            "single_draw_both_worlds_hits": ps_both_hits, "noise_exceeded_bounded_support_count": ps_noise_exceeded_support,
            "decoder_exactness_errors": ps_decoder_err, "claims_worst_case_uniqueness": False, "problems": ps_records,
        },
        "verifier_negative_self_tests": {
            "rogue_forged_unique_caught": rogue_caught, "rogue_multi_class_unique_flagged": rogue_ev["multi_class_unique"],
            "rogue_dropped_compat_flagged": rogue_ev["dropped_compatible_class"],
            "selective_abstention_gaming_rejected_by_adjudicator": (not adj_g["passed"]),
            "selective_abstention_single_class_abstained_count": ag_hs["single_class_abstained"],
            "shared_exact_weak_selector_rejected_vs_sum_pi": (not adj_w["passed"]), "pass": anti_gaming_pass,
        },
        "overall_pass": g3_pass,
    }


# ============================================================================
# File Binding, Immutable Receipt Writer, & Pipeline Entry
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
    "global_hard_stop_immediate_abort": [
        "Verifier hard-stop precedence: always takes precedence over single-gate rules; immediately aborts with 0o444 partial-prefix failure receipt",
        "Section 1 isolation, seccomp-BPF EPERM, UID/groups/flags, non-leakage, SE(3)/relabeling equivariance, SO(3) validity",
        "Any invalid SO(3) pose/mode, out-of-Omega mode, library mismatch, S0 anchor mismatch, top-level/mode/disjointness mismatch, hit > proposal_covered, non-unique non-null selected_cid/selected_class/(R,t), declared budget mismatch, infeasible pose/mode (>1e-9), or any L1/0B-2 worker status/decision/nuisance-parameter disagreement with independent verifier (including L1/0B-2 counterexamples)",
        "Any Gate 0B-1/2/3 mandatory indistinguishable/infeasible counterexample returning UNIQUE_POSE / UNIQUE_CLASS",
        "Any Gate 0B-3 commitment/optimality tamper, frozen_state mismatch, y_obs_rat echo mismatch, wrong_unique, true_eliminated, empty_accepted, single_class_abstained, multi_class_unique, or dropped_compatible_class (including prob_stress)",
    ],
    "blocks_single_gate": [
        "Applies strictly to outputs passing full independent verification above",
        "Gate 0B-1 L1/L2 analytical < 20/20, hetero < 16/20, paired net < +4 vs S0 or S_perm, perm_unidentified > 0, L1_uncov < 10/10, verifier-consistent L2 continuous counterexample missing expected feasible modes (without false-unique), attempt cap exhausted",
        "Gate 0B-2 Joint < 16/20, paired net < +4 vs S_loc or S_loc+S_scram, scram_unidentified > 0, sloc_unique_center_identifiable > 0, attempt cap exhausted",
        "Gate 0B-3 analytical < 20/20, main < 16/20, net < +4.0 vs ctrl_zero/ctrl_repeat/ctrl_rand/sum_p_i, main-book p_i outside [1/4,3/4], per-problem E[H_rand] != p_i, pi1 sanity fail, attempt cap exhausted",
    ],
    "diagnostic_only": [
        "Gate 0B-1 Layer 1 Sub-book 1b & Layer 2 Sub-book 2b weak/noisy/contaminated summaries (full denominator 20; both explicitly store n_unique_correct/wrong/ambiguous/refused)",
        "Gate 0B-2 secondary one-shot frozen-parameter q_hold residual (AR(1) adjacent-bin rho=0.35 disclosed)",
        "Gate 0B-3 secondary hetero sub-interval H and 20-problem unbounded Gaussian single-draw stress book (noise_exceeded_bounded_support separated from decoder exactness)",
    ],
}


def run_harness_pipeline(
    *,
    mode: str,
    out_json: Path,
    annex_md: Path,
    seed_namespace: Optional[str] = None,
    sealed_vault_sentinel: Optional[Path] = None,
    expected_manifest: Optional[Dict[str, str]] = None,
    controller_info: Optional[Dict[str, Any]] = None,
    inject_sec1_fault: bool = False,
    inject_midrun_0b1_fault: bool = False,
) -> int:
    _WORKER_AUDIT.reset()
    t0 = time.monotonic()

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
        if expected_manifest is None or not seed_namespace:
            raise HardStopError("ERR_OFFICIAL_REQUIRES_MANIFEST_AND_SEED_NS", {})
        if not isinstance(seed_namespace, str) or seed_namespace != seed_namespace.strip() or "DEV_UT" in seed_namespace.upper() or seed_namespace == DEV_SEED_NAMESPACE or len(seed_namespace) < 24:
            raise HardStopError("ERR_OFFICIAL_BAD_SEED_NAMESPACE", {"seed_namespace": seed_namespace})
        for info in (annex_info, common_info, worker_info, harness_info, ctrl_info):
            if info is None or info["mode"] != "0o444" or (info["uid"], info["gid"]) != (0, 0):
                raise HardStopError("ERR_OFFICIAL_SEALED_REQUIRES_ALL_0444_0_0", {"info": info})
        if annex_md.resolve() != (THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md").resolve():
            raise HardStopError("ERR_OFFICIAL_SEALED_BAD_ANNEX_PATH", {"path": str(annex_md.resolve())})
        seed_ns = seed_namespace
    else:
        seed_ns = seed_namespace or DEV_SEED_NAMESPACE

    gates_executed: List[str] = []
    partial_progress: Dict[str, Any] = {}
    sec1: Optional[Dict[str, Any]] = None
    g0b1: Optional[Dict[str, Any]] = None
    g0b2: Optional[Dict[str, Any]] = None
    g0b3: Optional[Dict[str, Any]] = None
    op_vault_audit: Dict[str, Any] = {"vault_isolation_status": "NOT_REACHED", "tested": False, "eacces_confirmed": None}

    def _emit_receipt(hard_stop: bool, hs_reason: Optional[str], hs_detail: Optional[Dict[str, Any]]) -> Tuple[int, str]:
        global_pass = (not hard_stop) and bool(sec1 and sec1["overall_pass"] and g0b1 and g0b1["overall_pass"] and g0b2 and g0b2["overall_pass"] and g0b3 and g0b3["overall_pass"])
        det_payload = {
            "schema": "phase7_card8_gate0b_zero_data_v7",
            "receipt_kind": ("HARD_STOP_PARTIAL_PREFIX_FAILURE_RECEIPT" if hard_stop else "COMPLETE_EVALUATION_RECEIPT"),
            "mode": mode, "seed_namespace": seed_ns,
            "hard_stop_triggered": hard_stop, "hard_stop_reason": hs_reason, "hard_stop_detail": hs_detail,
            "gates_executed": gates_executed,
            "partial_progress_prefix": (partial_progress if hard_stop and partial_progress else None),
            "prelock_binding": prelock_info, "annex_binding": annex_info,
            "code_bindings": {"common": common_info, "worker": worker_info, "harness": harness_info, "controller": ctrl_info},
            "governance_classification": GOVERNANCE_CLASSIFICATION,
            "worker_isolation_summary": {
                "n_isolated_worker_calls": _WORKER_AUDIT.n_calls, "n_0b3_pure_stdlib_calls": _WORKER_AUDIT.n_0b3_pure_stdlib_calls,
                "all_nobody_no_groups": _WORKER_AUDIT.all_nobody_ok, "all_flags_isolated_single_thread": _WORKER_AUDIT.all_flags_ok,
                "all_seccomp_network_eperm": _WORKER_AUDIT.all_seccomp_ok, "all_0b3_zero_numpy": _WORKER_AUDIT.all_0b3_zero_numpy,
                "all_worker_digests_verified": _WORKER_AUDIT.all_digest_verified,
            },
            "section1_isolation_and_invariance": sec1,
            "gate_0b1": g0b1, "gate_0b2": g0b2, "gate_0b3": g0b3,
            "global_gate0b_pass": global_pass,
        }
        det_sha = sha256_canonical(det_payload)
        out_obj = {
            "deterministic_payload": det_payload, "det_payload_sha256": det_sha,
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "wall_s": round(time.monotonic() - t0, 4), "pid": os.getpid(),
                "uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "egid": os.getegid(),
                "groups": sorted(os.getgroups()), "sys_flags_isolated": bool(sys.flags.isolated),
                "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "seccomp_network_blocked": seccomp_status,
                "sealed_vault_isolation_audit": op_vault_audit,
                "controller_info": controller_info,
            },
        }
        _write_immutable_receipt(out_json, out_obj)
        rc = 2 if hard_stop else (0 if global_pass else 1)
        return rc, det_sha

    try:
        sec1, op_vault_audit = run_section1_isolation_suite(seed_ns, sealed_vault_sentinel=sealed_vault_sentinel, inject_fault=inject_sec1_fault)
        if not sec1["overall_pass"]:
            rc, det_sha = _emit_receipt(True, "SECTION1_ISOLATION_OR_INVARIANCE_FAILED", None)
            print(f"CARD8_GATE0B_V7_HARD_STOP mode={mode} reason=SECTION1_FAILED det_payload_sha256={det_sha}")
            return rc
        gates_executed.append("section1")

        g0b1 = run_gate0b1(seed_ns, partial_progress=partial_progress, inject_midrun_fault=inject_midrun_0b1_fault)
        gates_executed.append("gate_0b1")

        g0b2 = run_gate0b2(seed_ns, partial_progress=partial_progress)
        gates_executed.append("gate_0b2")

        g0b3 = run_gate0b3(seed_ns, partial_progress=partial_progress)
        gates_executed.append("gate_0b3")

        rc, det_sha = _emit_receipt(False, None, None)
        print(
            f"CARD8_GATE0B_V7_DONE mode={mode} global_pass={rc == 0} "
            f"sec1={sec1['overall_pass']} 0b1={g0b1['overall_pass']} 0b2={g0b2['overall_pass']} 0b3={g0b3['overall_pass']} "
            f"worker_calls={_WORKER_AUDIT.n_calls} det_payload_sha256={det_sha}"
        )
        return rc
    except HardStopError as hse:
        rc, det_sha = _emit_receipt(True, hse.code, hse.detail)
        print(f"CARD8_GATE0B_V7_HARD_STOP mode={mode} reason={hse.code} worker_calls={_WORKER_AUDIT.n_calls} det_payload_sha256={det_sha}")
        return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 7 Card #8 Stage II Gate 0B Harness v7 (invoked via trusted controller)")
    ap.add_argument("--mode", choices=["dev_ut", "official_sealed"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=str(THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC7.md"))
    ap.add_argument("--inject-sec1-fault", action="store_true")
    args = ap.parse_args()
    return run_harness_pipeline(mode=args.mode, out_json=Path(args.out_json), annex_md=Path(args.annex_md), inject_sec1_fault=bool(args.inject_sec1_fault))


if __name__ == "__main__":
    raise SystemExit(main())
