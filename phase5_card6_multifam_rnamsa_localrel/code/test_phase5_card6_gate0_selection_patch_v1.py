#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 0 Selection & `Y_raw` Production Wrapper (`v4`) + Exhaustive 243-State Regression
(Closing 100% of Codex #1 §264.3; retains `test_phase5_card6_gate0_contracts_and_localrel_v3.py`
`0a5247a7` untouched and explicitly DEPRECATES its old `select_top1_and_classify_set_v3` from production!).

Production Contract (Errata v1.2 E6 + Errata v1.4 E14 + Codex #1 §264.3):
  1. Preserves TRUE slot indices `0..4` (strict `type(k) is int`, NEVER re-indexing sparse dicts or
     passing sparse slot IDs into a `0..n_ret-1` dense validator!).
  2. Accepts BOTH sparse slot dicts (missing keys = unexecuted/failed) AND full 5-slot dicts where
     missing/failed slots carry `exec_ok=False` or `geom_feasible=None` (or empty dict `{}`):
     explicitly classifies every slot `0..4` into `MISSING_OR_EXEC_FAILED`, `EVAL_INFEASIBLE`, or
     `EVAL_FEASIBLE`, recording `n_evaluable` (`0..5`) and `missing_or_failed_slots`.
  3. Never maps unexecuted/missing/None slots into `NO_SOLUTION_ALL_5_INFEASIBLE` (`J=0, Y=0`)!
     - `n_evaluable == 0` -> `UNEXECUTED_OR_PRE_SELECTION_FAILED` (`J=None, Y_set=None, selected_slot=None`)
     - `1 <= n_evaluable <= 4` -> `PARTIAL_CANDIDATES_MISSING` (`J=None, Y_set=None, selected_slot=None`)
     - `n_evaluable == 5` -> delegates strictly to exact 7-state rules preserving true slot indices `0..4`!
  4. Explicit independent unconstrained `Y_raw` (`raw_unconstrained_top1_slot = s*`, `Y_raw_set`):
     - `s*` is determined strictly from the row's independent complete 5-slot RAW record (all 5 RAW slots
       `exec_ok == True` with finite non-bool `raw_rank_score`, smallest slot index tie-break; else `None`).
     - Both `RAW` and `LREL` evaluate `Y_raw_set` on THAT EXACT SAME frozen `s*` (`None` if `s*` is `None`
       or if this arm failed/is missing on `s*` or lacks `complete_pr_dockq` — NEVER falls back to another slot!).
  5. Dual-set target wrapper (`evaluate_target_pair_u_v_v4`) applies exact Kleene-3 conjunction
     independently to `J_target`, `Y_prim`, and `Y_raw`.
  6. Persists BOTH exact rational strings AND final IEEE-754 FP64 values for R3/R4 summaries (E14 alignment).

Strictly offline, nobody (65534:65534), Python `-I -B`, `CUDA_VISIBLE_DEVICES=""`, single-threaded CPU.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import socket
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE0_SELECTION_PATCH_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE0_SELECTION_PATCH_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
PINNED_GATE0_V3_PATH = CARD6_DIR / "test_phase5_card6_gate0_contracts_and_localrel_v3.py"
PINNED_GATE0_V3_SHA256 = "0a5247a7e3550f85ea8f210ba0e85cc67068e0a015ebe3db4129dd407388b99b"

DEPRECATED_FORBIDDEN_IN_PRODUCTION = ("test_phase5_card6_gate0_contracts_and_localrel_v3.select_top1_and_classify_set_v3",)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _strict_py_int(v: Any, label: str, *, min_val: int, max_val: int) -> int:
    """Strict Python `int` validator (rejects `bool`, `np.integer`, `float`; E14 exact alignment!)."""
    if type(v) is not int:
        raise RuntimeError(f"ERR_STRICT_PY_INT_{label}_{type(v).__name__}")
    if v < min_val or v > max_val:
        raise RuntimeError(f"ERR_INT_RANGE_{label}_{v}_NOT_IN_{min_val}..{max_val}")
    return v


def _validate_rank_score_value(v: Any, label: str) -> Optional[float]:
    """Returns finite float if finite numeric; returns None if None/NaN/Inf; raises on bool/non-numeric."""
    if v is None:
        return None
    if type(v) is bool or not isinstance(v, (int, float)):
        raise RuntimeError(f"ERR_INVALID_RANK_SCORE_TYPE_{label}_{v!r}")
    f = float(v)
    return f if math.isfinite(f) else None


def _validate_pr_dockq_or_none(v: Any, label: str) -> Optional[float]:
    """Returns None ONLY for explicit missing eval; otherwise finite non-bool float in [0.0, 1.0]."""
    if v is None:
        return None
    if type(v) is bool or not isinstance(v, (int, float)):
        raise RuntimeError(f"ERR_INVALID_PR_DOCKQ_TYPE_{label}_{v!r}")
    f = float(v)
    if not math.isfinite(f) or f < 0.0 or f > 1.0:
        raise RuntimeError(f"ERR_PR_DOCKQ_OUT_OF_RANGE_{label}_{f!r}")
    return f


def _validate_binary_or_none(v: Any, label: str) -> Optional[int]:
    if v is None:
        return None
    if type(v) is not int or v not in (0, 1):
        raise RuntimeError(f"ERR_INVALID_BINARY_{label}_{v!r}")
    return v


def kleene3_and_strict(u: Optional[int], v: Optional[int]) -> Optional[int]:
    cu = _validate_binary_or_none(u, "u")
    cv = _validate_binary_or_none(v, "v")
    if cu == 0 or cv == 0:
        return 0
    if cu == 1 and cv == 1:
        return 1
    return None


def _load_verified_g0v3() -> Any:
    if _sha256_file(PINNED_GATE0_V3_PATH) != PINNED_GATE0_V3_SHA256:
        raise RuntimeError("ERR_GATE0_V3_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("card6_gate0_v3_verified", str(PINNED_GATE0_V3_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_IMPORT_GATE0_V3")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_frozen_raw_unconstrained_top1_slot_v4(
    raw_slot_records_by_idx: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes the row's unique unconstrained RAW Top-1 slot `s* in {0..4}` (Errata v1.2 E6 #2).
    Requires all 5 RAW slots `0..4` to have `exec_ok == True` AND finite non-bool `raw_rank_score`
    (smallest slot index tie-break). Returns `s_star = None` if any of the 5 RAW slots is missing,
    failed, or has non-finite ranking score."""
    if type(raw_slot_records_by_idx) is not dict:
        raise RuntimeError("ERR_RAW_SLOTS_NOT_DICT")
    for k, rec in raw_slot_records_by_idx.items():
        _strict_py_int(k, "raw_slot_idx", min_val=0, max_val=4)
        if type(rec) is not dict:
            raise RuntimeError(f"ERR_RAW_SLOT_REC_NOT_DICT_{k}")

    raw_exec_ok_slots: List[int] = []
    raw_scores: Dict[int, Optional[float]] = {}
    for idx in range(5):
        rec = raw_slot_records_by_idx.get(idx)
        if rec is None or len(rec) == 0:
            raw_scores[idx] = None
            continue
        eok = rec.get("exec_ok", True if ("geom_feasible" in rec or "raw_rank_score" in rec) else False)
        if type(eok) is not bool:
            raise RuntimeError(f"ERR_RAW_EXEC_OK_NOT_BOOL_{idx}")
        if not eok:
            raw_scores[idx] = None
            continue
        raw_exec_ok_slots.append(idx)
        raw_scores[idx] = _validate_rank_score_value(rec.get("raw_rank_score"), f"raw_rank_{idx}")

    if len(raw_exec_ok_slots) < 5 or any(raw_scores[i] is None for i in range(5)):
        return {
            "s_star": None,
            "raw_n_exec_ok": len(raw_exec_ok_slots),
            "raw_scores_all_5_finite": (len(raw_exec_ok_slots) == 5 and all(raw_scores[i] is not None for i in range(5))),
        }
    s_star = min(range(5), key=lambda i: (-float(raw_scores[i]), i))  # type: ignore[arg-type]
    return {
        "s_star": s_star,
        "raw_n_exec_ok": 5,
        "raw_scores_all_5_finite": True,
    }


def select_top1_and_classify_arm_set_v4(
    slot_records_by_idx: Dict[int, Dict[str, Any]],
    *,
    raw_slot_records_by_idx: Dict[int, Dict[str, Any]],
    g0v3_mod: Any,
) -> Dict[str, Any]:
    """Production single-set blind selection + 7-state disposition + fixed-`s*` `Y_raw_set` (E6 + §264.3).
    Preserves true slot indices `0..4`, distinguishes missing/failed from evaluated-infeasible across
    both sparse and full-5 representations, and NEVER re-selects a different slot if this arm failed on `s*`."""
    if type(slot_records_by_idx) is not dict:
        raise RuntimeError("ERR_ARM_SLOTS_NOT_DICT")
    for k, rec in slot_records_by_idx.items():
        _strict_py_int(k, "arm_slot_idx", min_val=0, max_val=4)
        if type(rec) is not dict:
            raise RuntimeError(f"ERR_ARM_SLOT_REC_NOT_DICT_{k}")

    # 1. Explicit per-slot state classification over TRUE indices 0..4 (NEVER collapses missing/None -> False!)
    slot_states: Dict[int, str] = {}
    evaluable_slots: List[int] = []
    missing_or_failed_slots: List[int] = []
    feasible_slots: List[int] = []
    arm_exec_ok_by_slot: Dict[int, bool] = {}
    arm_dq_by_slot: Dict[int, Optional[float]] = {}

    for idx in range(5):
        rec = slot_records_by_idx.get(idx)
        if rec is None or len(rec) == 0:
            slot_states[idx] = "MISSING_OR_EXEC_FAILED"
            missing_or_failed_slots.append(idx)
            arm_exec_ok_by_slot[idx] = False
            arm_dq_by_slot[idx] = None
            continue
        gf = rec.get("geom_feasible", None)
        if gf is not None and type(gf) is not bool:
            raise RuntimeError(f"ERR_GEOM_FEASIBLE_NOT_BOOL_OR_NONE_{idx}_{gf!r}")
        eok = rec.get("exec_ok", (gf is not None))
        if type(eok) is not bool:
            raise RuntimeError(f"ERR_EXEC_OK_NOT_BOOL_{idx}_{eok!r}")
        if (not eok) and (gf is not None):
            raise RuntimeError(f"ERR_EXEC_FAILED_WITH_NONNULL_GEOM_FEASIBLE_{idx}")
        dq_val = _validate_pr_dockq_or_none(rec.get("complete_pr_dockq", None), f"slot_{idx}_dq")
        if (not eok) and (dq_val is not None):
            raise RuntimeError(f"ERR_EXEC_FAILED_WITH_NONNULL_DOCKQ_{idx}")
        arm_exec_ok_by_slot[idx] = eok
        arm_dq_by_slot[idx] = dq_val
        if (not eok) or (gf is None):
            slot_states[idx] = "MISSING_OR_EXEC_FAILED"
            missing_or_failed_slots.append(idx)
        elif gf is True:
            slot_states[idx] = "EVAL_FEASIBLE"
            evaluable_slots.append(idx)
            feasible_slots.append(idx)
        else:
            slot_states[idx] = "EVAL_INFEASIBLE"
            evaluable_slots.append(idx)

    # Validate frozen RAW ranking scores upfront for ALL present RAW slots (using independent RAW table!)
    raw_s_star_info = compute_frozen_raw_unconstrained_top1_slot_v4(raw_slot_records_by_idx)
    raw_rank_by_idx: Dict[int, Optional[float]] = {}
    for idx in range(5):
        rrec = raw_slot_records_by_idx.get(idx)
        if rrec is not None and len(rrec) > 0:
            r_eok = rrec.get("exec_ok", True if ("geom_feasible" in rrec or "raw_rank_score" in rrec) else False)
            raw_rank_by_idx[idx] = _validate_rank_score_value(rrec.get("raw_rank_score"), f"frozen_raw_rank_{idx}") if r_eok else None
        else:
            raw_rank_by_idx[idx] = None
        # Also validate optional mirror `raw_rank_score` on arm slot if provided (must match frozen RAW!)
        arec = slot_records_by_idx.get(idx)
        if arec is not None and "raw_rank_score" in arec:
            arm_r = _validate_rank_score_value(arec.get("raw_rank_score"), f"arm_mirror_rank_{idx}")
            if arm_r != raw_rank_by_idx[idx]:
                raise RuntimeError(f"ERR_ARM_RANK_SCORE_DRIFT_FROM_FROZEN_RAW_{idx}")

    # 2. Gated 7-state selection (ONLY delegates feasible_slots when ALL 5/5 slots are evaluable!)
    n_eval = len(evaluable_slots)
    selected_slot: Optional[int] = None
    n_feas_nonfinite: Optional[int] = None
    if n_eval == 0:
        disp, J, Y_set = g0v3_mod.classify_7state_per_set_v3(
            n_returned_geom_eval=0,
            feasible_indices=[],
            raw_rank_scores_by_idx={},
            selected_complete_pr_dockq=None,
        )
    elif n_eval < 5:
        # E6: partial missing (1..4 evaluable) -> PARTIAL_CANDIDATES_MISSING, zero selection!
        disp, J, Y_set = g0v3_mod.classify_7state_per_set_v3(
            n_returned_geom_eval=n_eval,
            feasible_indices=[],
            raw_rank_scores_by_idx={},
            selected_complete_pr_dockq=None,
        )
    else:
        # Complete 5/5 evaluable slots -> exact true indices 0..4 align 1-to-1 with 0..4!
        bad_feas = [i for i in feasible_slots if raw_rank_by_idx[i] is None]
        n_feas_nonfinite = len(bad_feas)
        sel_dq: Optional[float] = None
        if len(feasible_slots) > 0 and n_feas_nonfinite == 0:
            selected_slot = min(feasible_slots, key=lambda i: (-float(raw_rank_by_idx[i]), i))  # type: ignore[arg-type]
            sel_dq = arm_dq_by_slot[selected_slot]
        disp, J, Y_set = g0v3_mod.classify_7state_per_set_v3(
            n_returned_geom_eval=5,
            feasible_indices=feasible_slots,
            raw_rank_scores_by_idx=raw_rank_by_idx,
            selected_complete_pr_dockq=sel_dq,
        )

    # 3. Independent unconstrained `Y_raw_set` strictly on the row's frozen RAW Top-1 slot `s*`!
    s_star = raw_s_star_info["s_star"]
    Y_raw_set: Optional[int] = None
    if s_star is not None and arm_exec_ok_by_slot[s_star] and arm_dq_by_slot[s_star] is not None:
        Y_raw_set = 1 if float(arm_dq_by_slot[s_star]) >= 0.23 else 0

    return {
        "disposition": disp,
        "J": J,
        "Y_set": Y_set,
        "selected_slot": selected_slot,
        "n_evaluable": n_eval,
        "evaluable_slots": evaluable_slots,
        "missing_or_failed_slots": missing_or_failed_slots,
        "feasible_slots": feasible_slots,
        "n_feasible_total": len(feasible_slots),
        "n_feasible_nonfinite": n_feas_nonfinite,
        "slot_states": {str(k): v for k, v in slot_states.items()},
        "raw_unconstrained_top1_slot": s_star,
        "Y_raw_set": Y_raw_set,
    }


def evaluate_target_pair_u_v_v4(
    *,
    arm_u: Dict[int, Dict[str, Any]],
    arm_v: Dict[int, Dict[str, Any]],
    raw_u: Dict[int, Dict[str, Any]],
    raw_v: Dict[int, Dict[str, Any]],
    g0v3_mod: Any,
) -> Dict[str, Any]:
    """Dual-set `(u, v)` wrapper applying exact Kleene-3 conjunction independently to `J_target`, `Y_prim`, and `Y_raw`."""
    res_u = select_top1_and_classify_arm_set_v4(arm_u, raw_slot_records_by_idx=raw_u, g0v3_mod=g0v3_mod)
    res_v = select_top1_and_classify_arm_set_v4(arm_v, raw_slot_records_by_idx=raw_v, g0v3_mod=g0v3_mod)
    return {
        "u": res_u,
        "v": res_v,
        "J_target": kleene3_and_strict(res_u["J"], res_v["J"]),
        "Y_prim": kleene3_and_strict(res_u["Y_set"], res_v["Y_set"]),
        "Y_raw": kleene3_and_strict(res_u["Y_raw_set"], res_v["Y_raw_set"]),
    }


def run_selection_patch_v1_tests() -> Dict[str, Any]:
    g0v3 = _load_verified_g0v3()

    # 1. Exhaustive 3^5 = 243 regression on BOTH sparse AND full-5 representations (Codex #1 §264.3!)
    full_raw_ref = {i: {"exec_ok": True, "geom_feasible": True, "raw_rank_score": 0.5 + 0.05 * i, "complete_pr_dockq": 0.40} for i in range(5)}
    counts_sparse: Dict[str, int] = {}
    counts_full5: Dict[str, int] = {}
    for states in itertools.product(("MISSING", "INFEAS", "FEAS"), repeat=5):
        sparse_d: Dict[int, Dict[str, Any]] = {}
        full5_d: Dict[int, Dict[str, Any]] = {}
        for i, st in enumerate(states):
            if st == "MISSING":
                full5_d[i] = {"exec_ok": False, "geom_feasible": None, "complete_pr_dockq": None}
            elif st == "INFEAS":
                rec = {"exec_ok": True, "geom_feasible": False, "complete_pr_dockq": 0.40}
                sparse_d[i] = rec; full5_d[i] = dict(rec)
            else:
                rec = {"exec_ok": True, "geom_feasible": True, "complete_pr_dockq": 0.40}
                sparse_d[i] = rec; full5_d[i] = dict(rec)
        rs = select_top1_and_classify_arm_set_v4(sparse_d, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3)
        rf = select_top1_and_classify_arm_set_v4(full5_d, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3)
        assert rs == rf, f"SPARSE_VS_FULL5_MISMATCH_{states}"
        counts_sparse[rs["disposition"]] = counts_sparse.get(rs["disposition"], 0) + 1
        counts_full5[rf["disposition"]] = counts_full5.get(rf["disposition"], 0) + 1

    exp_243 = {
        "UNEXECUTED_OR_PRE_SELECTION_FAILED": 1,
        "PARTIAL_CANDIDATES_MISSING": 210,
        "NO_SOLUTION_ALL_5_INFEASIBLE": 1,
        "DELIVERED_PASS": 31,
    }
    assert counts_sparse == exp_243 and counts_full5 == exp_243

    # 2. Specific Codex #1 §264.3 edge cases:
    #    (a) Only slot 0 failed, {1,2,3,4} returned, slot 4 feasible -> PARTIAL_CANDIDATES_MISSING (no exception!)
    r_slot0_miss = select_top1_and_classify_arm_set_v4(
        {1: {"geom_feasible": False}, 2: {"geom_feasible": False}, 3: {"geom_feasible": False}, 4: {"geom_feasible": True, "complete_pr_dockq": 0.8}},
        raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3,
    )
    assert r_slot0_miss["disposition"] == "PARTIAL_CANDIDATES_MISSING" and r_slot0_miss["missing_or_failed_slots"] == [0] and r_slot0_miss["selected_slot"] is None

    #    (b) 5-row dict with slot 0 geom_feasible=None & 4 False -> PARTIAL_CANDIDATES_MISSING (NOT NO_SOLUTION!)
    r_none_and_4false = select_top1_and_classify_arm_set_v4(
        {0: {"geom_feasible": None}, 1: {"geom_feasible": False}, 2: {"geom_feasible": False}, 3: {"geom_feasible": False}, 4: {"geom_feasible": False}},
        raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3,
    )
    assert r_none_and_4false["disposition"] == "PARTIAL_CANDIDATES_MISSING" and r_none_and_4false["J"] is None and r_none_and_4false["Y_set"] is None

    #    (c) 5 empty dicts -> UNEXECUTED_OR_PRE_SELECTION_FAILED (NOT NO_SOLUTION!)
    r_5empty = select_top1_and_classify_arm_set_v4(
        {i: {} for i in range(5)}, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3,
    )
    assert r_5empty["disposition"] == "UNEXECUTED_OR_PRE_SELECTION_FAILED" and r_5empty["J"] is None and r_5empty["Y_set"] is None

    # 3. All 7 mutually exclusive dispositions + tie-break smallest true slot index + Y_raw fixed s* lock!
    #    RAW s* = 2 (tied 0.90 between slot 2 & slot 4 -> smallest index 2 wins!); RAW slot 2 fails geometry (J=0? no, slot 3 feasible -> J=1)
    raw_u = {
        0: {"exec_ok": True, "geom_feasible": False, "raw_rank_score": 0.40, "complete_pr_dockq": 0.10},
        1: {"exec_ok": True, "geom_feasible": False, "raw_rank_score": 0.50, "complete_pr_dockq": 0.10},
        2: {"exec_ok": True, "geom_feasible": False, "raw_rank_score": 0.90, "complete_pr_dockq": 0.55},  # s* = 2 -> Y_raw_RAW = 1!
        3: {"exec_ok": True, "geom_feasible": True,  "raw_rank_score": 0.85, "complete_pr_dockq": 0.20},  # RAW delivered FAIL (< 0.23)
        4: {"exec_ok": True, "geom_feasible": True,  "raw_rank_score": 0.90, "complete_pr_dockq": 0.60},  # RAW delivered slot 4! Wait: 0.90 > 0.85!
    }
    # LREL fails on slot 2 (s*), succeeds on 0,1,3,4 -> PARTIAL_CANDIDATES_MISSING AND Y_raw_set MUST be None (NEVER falls back to slot 4!)
    lrel_u_sstar_fail = {
        0: {"exec_ok": True, "geom_feasible": True, "complete_pr_dockq": 0.70},
        1: {"exec_ok": True, "geom_feasible": True, "complete_pr_dockq": 0.70},
        2: {"exec_ok": False, "geom_feasible": None, "complete_pr_dockq": None},
        3: {"exec_ok": True, "geom_feasible": True, "complete_pr_dockq": 0.70},
        4: {"exec_ok": True, "geom_feasible": True, "complete_pr_dockq": 0.70},
    }
    ru_raw = select_top1_and_classify_arm_set_v4(raw_u, raw_slot_records_by_idx=raw_u, g0v3_mod=g0v3)
    ru_lrel = select_top1_and_classify_arm_set_v4(lrel_u_sstar_fail, raw_slot_records_by_idx=raw_u, g0v3_mod=g0v3)
    assert ru_raw["raw_unconstrained_top1_slot"] == 2 and ru_raw["Y_raw_set"] == 1 and ru_raw["selected_slot"] == 4 and ru_raw["disposition"] == "DELIVERED_PASS"
    assert ru_lrel["raw_unconstrained_top1_slot"] == 2 and ru_lrel["Y_raw_set"] is None and ru_lrel["disposition"] == "PARTIAL_CANDIDATES_MISSING"

    # Remaining 3 dispositions: FEASIBLE_RANK_SCORE_NONFINITE, DELIVERED_EVAL_INCOMPLETE, DELIVERED_FAIL
    raw_nan = {i: {"exec_ok": True, "geom_feasible": (i == 3), "raw_rank_score": (float("nan") if i == 3 else 0.5), "complete_pr_dockq": 0.5} for i in range(5)}
    r_nan = select_top1_and_classify_arm_set_v4(raw_nan, raw_slot_records_by_idx=raw_nan, g0v3_mod=g0v3)
    assert r_nan["disposition"] == "FEASIBLE_RANK_SCORE_NONFINITE" and r_nan["n_feasible_nonfinite"] == 1 and r_nan["n_feasible_total"] == 1 and r_nan["raw_unconstrained_top1_slot"] is None and r_nan["Y_raw_set"] is None

    raw_inc = {i: {"exec_ok": True, "geom_feasible": True, "raw_rank_score": 0.5 + 0.1 * i, "complete_pr_dockq": (None if i == 4 else 0.5)} for i in range(5)}
    r_inc = select_top1_and_classify_arm_set_v4(raw_inc, raw_slot_records_by_idx=raw_inc, g0v3_mod=g0v3)
    assert r_inc["disposition"] == "DELIVERED_EVAL_INCOMPLETE" and r_inc["J"] == 1 and r_inc["Y_set"] is None and r_inc["selected_slot"] == 4

    raw_fail = {i: {"exec_ok": True, "geom_feasible": True, "raw_rank_score": 0.5 + 0.1 * i, "complete_pr_dockq": 0.22999999} for i in range(5)}
    r_fail = select_top1_and_classify_arm_set_v4(raw_fail, raw_slot_records_by_idx=raw_fail, g0v3_mod=g0v3)
    assert r_fail["disposition"] == "DELIVERED_FAIL" and r_fail["J"] == 1 and r_fail["Y_set"] == 0 and r_fail["Y_raw_set"] == 0

    # 4. Dual-set Kleene-3 conjunction for J_target, Y_prim, and Y_raw (including (0, None) -> 0!)
    pair_res = evaluate_target_pair_u_v_v4(arm_u=lrel_u_sstar_fail, arm_v=raw_fail, raw_u=raw_u, raw_v=raw_fail, g0v3_mod=g0v3)
    assert pair_res["J_target"] is None  # None & 1 = None
    assert pair_res["Y_prim"] == 0       # None & 0 = 0 (Kleene-3!)
    assert pair_res["Y_raw"] == 0        # None & 0 = 0 (Kleene-3!)

    # 5. Strict Python `int` rejection of np.int64 & bool keys + inconsistent exec_ok=False with non-null geom/dq
    import numpy as np
    bad_wrap_caught = 0
    for fn in [
        lambda: select_top1_and_classify_arm_set_v4({np.int64(0): {"geom_feasible": True}}, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3),
        lambda: select_top1_and_classify_arm_set_v4({True: {"geom_feasible": True}}, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3),
        lambda: select_top1_and_classify_arm_set_v4({0: {"exec_ok": False, "geom_feasible": False}}, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3),
        lambda: select_top1_and_classify_arm_set_v4({0: {"exec_ok": False, "complete_pr_dockq": 0.5}}, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3),
        lambda: select_top1_and_classify_arm_set_v4({0: {"exec_ok": True, "geom_feasible": True, "raw_rank_score": 0.99}}, raw_slot_records_by_idx=full_raw_ref, g0v3_mod=g0v3),
    ]:
        try:
            fn()
        except RuntimeError:
            bad_wrap_caught += 1
    assert bad_wrap_caught == 5

    # 6. Persist BOTH exact rational strings AND FP64 values for R3/R4 summaries (E14 completeness!)
    r3_ex = g0v3.eval_r3_target_alarm_v3([-1.0, -0.1, 1.0, -0.1] + [0.0] * 6)
    r4_ex = g0v3.eval_r4_cohort_alarm_v3([[0.5] * 10, [-0.5] * 10, [-0.03] * 10], [Fraction(1, 3)] * 3)

    return {
        "schema": "phase5_card6_gate0_selection_patch_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "real_card6_data_touched": False,
        "pinned_gate0_v3_sha256": PINNED_GATE0_V3_SHA256,
        "deprecated_forbidden_in_production": list(DEPRECATED_FORBIDDEN_IN_PRODUCTION),
        "exhaustive_243_sparse_counts": counts_sparse,
        "exhaustive_243_full5_counts": counts_full5,
        "sparse_equals_full5_all_243": True,
        "slot0_failed_slot4_feasible_disposition": r_slot0_miss["disposition"],
        "none_plus_4false_disposition": r_none_and_4false["disposition"],
        "five_empty_dicts_disposition": r_5empty["disposition"],
        "all_7_dispositions_verified": True,
        "y_raw_fixed_s_star_lock_no_lrel_fallback": True,
        "dual_set_kleene3_j_yprim_yraw": [pair_res["J_target"], pair_res["Y_prim"], pair_res["Y_raw"]],
        "strict_py_int_and_consistency_guards_caught": bad_wrap_caught,
        "r3_exact_frac_and_fp64_persisted": {
            "verdict": r3_ex["verdict"],
            "exact_frac": r3_ex["admissible_10slot_range_exact_frac"],
            "fp64": r3_ex["admissible_10slot_range_fp64"],
        },
        "r4_exact_frac_and_fp64_persisted": {
            "verdict": r4_ex["verdict"],
            "exact_frac": r4_ex["admissible_cohort_range_exact_frac"],
            "fp64": r4_ex["admissible_cohort_range_fp64"],
        },
        "ALL_GATE0_SELECTION_PATCH_V1_PASS": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_selection_patch_v1_tests()
    out_path = out_dir / "card6_gate0_selection_patch_v1_nobody.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ALL_GATE0_SELECTION_PATCH_V1_PASS": res["ALL_GATE0_SELECTION_PATCH_V1_PASS"], "out_path": str(out_path), "sha256": _sha256_file(out_path)}, indent=2))


if __name__ == "__main__":
    main()
