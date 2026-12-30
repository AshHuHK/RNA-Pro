#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 3C v2 — Single Locked Reference Evaluator & Pre-Locked Statistical Engine
(Full Closure of Codex #1 §246.3 & §246.4; retains v1 2459c81b untouched).

Closures over v1 (`2459c81b`):
  1. Production Cohort Metadata Loader (`load_frozen_cohort_metadata`): reads exact real schema keys
     (`recon["reconciliation_rows"]`, `cl_idx["frozen_cluster_graph"]["components"]`, `comp["member_pdb_ids"]`,
     cross-checked against `weights_by_pdb_id`), dynamically derives coverage strata from
     `nhmmer_accounting.dedup_nonquery_valid_rows < 10` (never hardcodes target IDs), AND executes the exact
     production metadata loader + full aggregation path inside `--mode synthetic_unit_test`!
  2. Zero Early Rounding: all `>= 0.23` binary thresholds, continuous deltas, and `1e-6` Fold-vs-Interface
     conflict checks operate strictly on full unrounded IEEE-754 float64 values.
  3. Complete Native PR Interface Set Gate via new frozen companion worker `dockq_card5_full_iface_worker_v1.py`
     (`b92848ae`, leaving historical `df74dc9f` untouched): requires complete 1-to-1 type-compatible bijection
     (`native_to_pred`), exact native PR interface set equality, and all-finite per-interface scores; ANY
     missing/non-finite native PR interface classifies strictly as `UNKNOWN` (`UNEXECUTED_OR_EVAL_FAILED`).
  4. Canonical RNA Residue Position Preservation for 3D native BP `|j - i| >= 4` (unresolved internal gaps
     never collapse `(0, 4)` into `(0, 3)`), unmapped polymer residue logging, bijective 1-to-1 BA1 copy-count
     chain verification, mmCIF `_entry.id` + `_pdbx_audit_revision_history` audit, restricted `weights_only=True`
     `.pt` loading, full pre-unseal digest/permission verification before any fetch, strict non-reusable single-
     execution state lock with 4 separate chronological UTC timestamps, subgroup original-weight contribution
     (`A_sub`) alongside conditional renormalized mean (`A_sub / D_sub`), and full multi-metric/geometry/Fnat
     valid-ID + `I_joint` + conflict firewall.

Modes:
  - `--mode synthetic_unit_test --out_dir <empty_dir>` (`nobody`, `CUDA_VISIBLE_DEVICES=""`, network hard-blocked)
  - `--mode fetch_and_eval_locked_once --blind_dir <0555_3b_dir> --blind_audit_json <0444_aud_v2> --refs_dir <new_dir> --out_dir <empty_dir>` (`root` ONLY, Clash-only proxy `http://127.0.0.1:7890`, single execution!)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import socket
import stat
import string
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gemmi
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
CLASH_HTTP_PROXY = "http://127.0.0.1:7890"

# Cryptographically pinned upstream frozen scripts & reference-free ledgers
PINNED_G3_V3_PY = CARD5_DIR / "run_phase5_card5_gate3_h800_blind_v3.py"
PINNED_G3_V3_SHA = "682939186ca2de82d7a9ea006d3226f6e1a5db42be51d7b8109dcd83719e145d"
PINNED_AUD_V2_PY = CARD5_DIR / "audit_phase5_card5_gate3b_blind_lock_v2.py"
PINNED_AUD_V2_SHA = "5e22f79b6f7168ab53cda80e5368fe34490e1daf1f8f61e6751116ae482e4178"
PINNED_DOCKQ_WORKER = CARD5_DIR / "dockq_card5_full_iface_worker_v2.py"
PINNED_DOCKQ_WORKER_SHA = "c100a1f2ca7d388392fe8776af15f41d1b693611ad1d0c4dfc625225e046c9a7"

PINNED_MV_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_model_view_v4_nobody.json"
PINNED_MV_SHA = "baca87d8c4d67485e47d3ede2f3571c71e531e787d4e1f8ea7d47fa6ee519fbe"
PINNED_RECON_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_reconciliation_ledger_v4_nobody.json"
PINNED_RECON_SHA = "ae1baf7de4c9eb802cd7b3a21e7114df24776e44a0e00d17c2d3221b54d33d49"
PINNED_G1_PATH = CARD5_DIR / "live_gate1_v6_out" / "gate1_full_window_live_v6_nobody.json"
PINNED_G1_SHA = "b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff"
PINNED_CLUSTER_PATH = CARD5_DIR / "live_gate2_real_graph_and_rna_v3_out" / "gate2_real_track2_12node_cluster_weights_v3_nobody.json"
PINNED_CLUSTER_SHA = "eb4ef44436b5b433679543b5160ea38be3f572fe5d70961341cfe41c6b9f1ac6"
PINNED_RNA_PATH = CARD5_DIR / "live_gate2_real_graph_and_rna_v3_out" / "gate2_real_blind_rna_2d_and_msa_v3_nobody.json"
PINNED_RNA_SHA = "d75c69cede42b40cd90f4c0f2a4a9e0bea4922bc9954e4eb1ee55a15eb304dd7"

DOCKQ_PASS_THRESHOLD = 0.23
EXECUTED_ARMS = ("M0_OFF", "M0_Seq2D", "M1_OFF", "M1_Seq2D")
UNAVAIL_ARMS = ("M0_Shuffled2D", "M1_Shuffled2D")
NINE_CELL_KEYS = ("00", "01", "10", "11", "0?", "1?", "?0", "?1", "??")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}
AA1_TO_3 = {v: k for k, v in AA3_TO_1.items() if k not in ("MSE", "SEC", "PYL")}
RNA_RESNAMES = {"A", "C", "G", "U", "ADE", "CYT", "GUA", "URA"}
RNA_NORM_1 = {"A": "A", "ADE": "A", "C": "C", "CYT": "C", "G": "G", "GUA": "G", "U": "U", "URA": "U"}

CANONICAL_BP_HBONDS: Dict[Tuple[str, str], List[Tuple[str, str]]] = {
    ("A", "U"): [("N6", "O4"), ("N1", "N3")],
    ("U", "A"): [("O4", "N6"), ("N3", "N1")],
    ("G", "C"): [("O6", "N4"), ("N1", "N3"), ("N2", "O2")],
    ("C", "G"): [("N4", "O6"), ("N3", "N1"), ("O2", "N2")],
    ("G", "U"): [("O6", "N3"), ("N1", "O2")],
    ("U", "G"): [("N3", "O6"), ("O2", "N1")],
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _reject_const(tok: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_CONST_{tok}")


def json_loads_strict(txt: str) -> Any:
    return json.loads(txt, parse_constant=_reject_const)


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    json_loads_strict(data.decode("utf-8"))
    sha = hashlib.sha256(data).hexdigest()
    stage = Path(tempfile.mkdtemp(prefix=".tmp_ev2_", dir=str(dst.parent)))
    try:
        tmp = stage / dst.name
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(str(tmp), str(dst))
        assert sha256_file(dst) == sha
        return sha
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def safe_fp64_or_none(v: Any) -> Optional[float]:
    """Full-precision IEEE-754 float64 without ANY rounding (§246.3 #2)."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def frac_rec(fr: Optional[Fraction]) -> Any:
    if fr is None:
        return None
    return {"exact": f"{fr.numerator}/{fr.denominator}" if fr.denominator != 1 else str(fr.numerator), "float": float(fr)}


# =============================================================================
# PART 1: PRODUCTION FROZEN COHORT METADATA LOADER (§246.3 #1, TESTED OFFLINE!)
# =============================================================================
def load_frozen_cohort_metadata() -> Dict[str, Any]:
    """Loads & cross-verifies ALL frozen reference-free Gate 1/2 cohort ledgers (`ae1baf7d`, `eb4ef444`,
    `d75c69ce`, `baca87d8`, `b6ff1061`). Executed identically in synthetic_unit_test AND production!"""
    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_RECON_PATH) == PINNED_RECON_SHA
    assert sha256_file(PINNED_G1_PATH) == PINNED_G1_SHA
    assert sha256_file(PINNED_CLUSTER_PATH) == PINNED_CLUSTER_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA

    mv = json_loads_strict(PINNED_MV_PATH.read_text(encoding="utf-8"))
    recon = json_loads_strict(PINNED_RECON_PATH.read_text(encoding="utf-8"))
    cl_idx = json_loads_strict(PINNED_CLUSTER_PATH.read_text(encoding="utf-8"))
    rna_idx = json_loads_strict(PINNED_RNA_PATH.read_text(encoding="utf-8"))

    rows = recon["reconciliation_rows"]
    assert isinstance(rows, list) and len(rows) == 12
    tid_to_recon: Dict[str, Dict[str, Any]] = {}
    pdb_to_tid: Dict[str, str] = {}
    for row in rows:
        tid = str(row["opaque_target_id"])
        pdb = str(row["pdb_id"])
        assert tid not in tid_to_recon and pdb not in pdb_to_tid
        tid_to_recon[tid] = row
        pdb_to_tid[pdb] = tid
    assert sorted(tid_to_recon.keys()) == [f"T{i:02d}" for i in range(1, 13)]

    fg = cl_idx["frozen_cluster_graph"]
    comps = fg["components"]
    wbp = fg["weights_by_pdb_id"]
    g_tot = int(fg["G_components"])
    assert g_tot == len(comps) == 3

    pdb_to_cluster: Dict[str, str] = {}
    pdb_to_w_ce: Dict[str, Fraction] = {}
    comp_sizes: Dict[str, int] = {}
    for comp in comps:
        cid = str(comp["component_id"])
        members = list(comp["member_pdb_ids"])
        assert len(members) == int(comp["size_ng"])
        comp_sizes[cid] = len(members)
        for pdb in members:
            assert pdb not in pdb_to_cluster
            w_calc = Fraction(1, g_tot * len(members))
            w_rec = wbp[pdb]
            assert w_rec["opaque_target_id"] == pdb_to_tid[pdb]
            assert w_rec["component_id"] == cid
            assert Fraction(int(w_rec["weight_num"]), int(w_rec["weight_den"])) == w_calc
            pdb_to_cluster[pdb] = cid
            pdb_to_w_ce[pdb] = w_calc
    assert len(pdb_to_cluster) == 12
    assert sum(pdb_to_w_ce.values(), Fraction(0)) == Fraction(1)

    rna_by_tid = {str(t["opaque_target_id"]): t for t in rna_idx["targets"]}
    mv_by_tid = {str(t["opaque_target_id"]): t for t in mv["targets"]}
    assert sorted(rna_by_tid.keys()) == sorted(tid_to_recon.keys()) == sorted(mv_by_tid.keys())

    # Dynamically derive coverage strata from `nhmmer_accounting.dedup_nonquery_valid_rows < 10` (NEVER hardcoded!)
    low_cov_tids: List[str] = []
    high_cov_tids: List[str] = []
    dedup_rows_by_tid: Dict[str, int] = {}
    for tid in sorted(tid_to_recon.keys()):
        dedup_n = int(rna_by_tid[tid]["nhmmer_accounting"]["dedup_nonquery_valid_rows"])
        dedup_rows_by_tid[tid] = dedup_n
        if dedup_n < 10:
            low_cov_tids.append(tid)
        else:
            high_cov_tids.append(tid)

    return {
        "tids_sorted": sorted(tid_to_recon.keys()),
        "tid_to_recon": tid_to_recon,
        "pdb_to_tid": pdb_to_tid,
        "pdb_to_cluster": pdb_to_cluster,
        "pdb_to_w_ce": pdb_to_w_ce,
        "comp_sizes": comp_sizes,
        "G_components": g_tot,
        "rna_by_tid": rna_by_tid,
        "mv_by_tid": mv_by_tid,
        "dedup_rows_by_tid": dedup_rows_by_tid,
        "low_cov_tids_dedup_lt10": low_cov_tids,
        "high_cov_tids_dedup_ge10": high_cov_tids,
    }


# =============================================================================
# PART 2: EXACT PRE-LOCKED CARD #5 STATISTICAL ENGINE (FULL FP64 + FRACTION)
# =============================================================================
def resolve_per_set_errata_v12_status(
    pre_eval_sel: Optional[Dict[str, Any]],
    *,
    pr_dockq_of_selected_top1: Optional[float],
    complete_pr_interfaces: bool,
    executed: bool = True,
) -> Tuple[str, Optional[int]]:
    """Map blind pre-eval status + UNROUNDED FP64 PR-DockQ + complete interface gate onto Errata v1.2 6 states."""
    if (not executed) or (pre_eval_sel is None):
        return "UNEXECUTED_OR_EVAL_FAILED", None
    st = pre_eval_sel.get("errata_v12_pre_eval_status")
    if st == "UNEXECUTED_OR_EVAL_FAILED":
        return "UNEXECUTED_OR_EVAL_FAILED", None
    if st == "PARTIAL_CANDIDATES_MISSING":
        return "PARTIAL_CANDIDATES_MISSING", None
    if st == "NO_SOLUTION_ALL_5_INFEASIBLE":
        return "NO_SOLUTION_ALL_5_INFEASIBLE", 0
    if st == "UNRANKABLE_NO_FINITE_RANKING_SCORE":
        return "UNRANKABLE_NO_FINITE_RANKING_SCORE", None
    if st == "SELECTED_PENDING_REF_EVAL":
        dq = safe_fp64_or_none(pr_dockq_of_selected_top1)
        if (not complete_pr_interfaces) or (dq is None):
            return "UNEXECUTED_OR_EVAL_FAILED", None
        if dq >= DOCKQ_PASS_THRESHOLD:
            return "DELIVERED_PASS", 1
        return "DELIVERED_FAIL_SCORE", 0
    return "UNEXECUTED_OR_EVAL_FAILED", None


def kleene_and3(su: Optional[int], sv: Optional[int]) -> Optional[int]:
    if su == 0 or sv == 0:
        return 0
    if su == 1 and sv == 1:
        return 1
    return None


def _range_dir(r_lo: Fraction, r_hi: Fraction) -> str:
    if r_lo == r_hi:
        if r_lo > 0:
            return "STRICTLY_POSITIVE"
        if r_lo < 0:
            return "STRICTLY_NEGATIVE"
        return "EXACT_ZERO"
    if r_lo > 0:
        return "STRICTLY_POSITIVE"
    if r_hi < 0:
        return "STRICTLY_NEGATIVE"
    return "SPANS_ZERO / INDEFINITE"


def compute_exact_binary_contrast(
    items: Sequence[Dict[str, Any]],
    *,
    z_key: str = "z",
    y_key: str = "y",
    w_key: str = "w",
    cluster_key: str = "cluster",
    require_unit_weight_sum: bool = True,
) -> Dict[str, Any]:
    """Exact rational (`Fraction`) implementation of `Errata v1.1 §2.1`.
    When `require_unit_weight_sum=False` (for unnormalized original-cohort subgroup contribution), preserves
    original weights `w_i` whose sum `W_sub <= 1` and reports `A_sub`, `D_sub`, `A_sub/D_sub`, and `[lo_sub, hi_sub]`."""
    n = len(items)
    if n == 0:
        return {
            "status": "NO_ESTIMAND",
            "n_targets": 0, "n_clusters": 0, "cross_cluster_robustness": "NO_ESTIMAND",
            "W_total": frac_rec(Fraction(0)), "D": None, "A": None, "A_over_D": None,
            "missingness_admissible_range": None,
            "missingness_admissible_range_label": "MISSING_DATA_ADMISSIBLE_RANGE_NOT_A_CONFIDENCE_INTERVAL",
            "nine_cell_counts": {k: 0 for k in NINE_CELL_KEYS},
            "nine_cell_weights": {k: frac_rec(Fraction(0)) for k in NINE_CELL_KEYS},
            "leave_one_cluster_out": {},
        }

    clusters = sorted({str(it[cluster_key]) for it in items})
    g = len(clusters)
    w_sum = sum((Fraction(it[w_key]) for it in items), Fraction(0))
    if require_unit_weight_sum:
        assert w_sum == Fraction(1), f"Weights must sum to 1 exactly, got {w_sum}"
    else:
        assert Fraction(0) < w_sum <= Fraction(1)

    counts = {k: 0 for k in NINE_CELL_KEYS}
    weights = {k: Fraction(0) for k in NINE_CELL_KEYS}
    D = Fraction(0)
    A = Fraction(0)
    lo = Fraction(0)
    hi = Fraction(0)

    def _sym(v: Optional[int]) -> str:
        return "?" if v is None else str(int(v))

    for it in items:
        z, y, w = it[z_key], it[y_key], Fraction(it[w_key])
        assert z in (0, 1, None) and y in (0, 1, None)
        ck = _sym(z) + _sym(y)
        counts[ck] += 1
        weights[ck] += w
        if z is not None and y is not None:
            D += w
            A += w * Fraction(y - z)
        y_lo, y_hi = (0, 1) if y is None else (y, y)
        z_lo, z_hi = (0, 1) if z is None else (z, z)
        lo += w * Fraction(y_lo - z_hi)
        hi += w * Fraction(y_hi - z_lo)

    a_over_d = (A / D) if D > 0 else None
    loco: Dict[str, Any] = {}
    if g == 1:
        cross_rob = "NONE_G_EQ_1"
    else:
        cross_rob = f"COMPUTED_OVER_G_EQ_{g}"
        for drop_c in clusters:
            rem = [it for it in items if str(it[cluster_key]) != drop_c]
            rem_w_sum = sum((Fraction(it[w_key]) for it in rem), Fraction(0))
            assert rem_w_sum > 0
            rem_norm = [{**it, w_key: Fraction(it[w_key]) / rem_w_sum} for it in rem]
            sub_D = sub_A = sub_lo = sub_hi = Fraction(0)
            for it in rem_norm:
                z, y, w = it[z_key], it[y_key], Fraction(it[w_key])
                if z is not None and y is not None:
                    sub_D += w
                    sub_A += w * Fraction(y - z)
                y_lo, y_hi = (0, 1) if y is None else (y, y)
                z_lo, z_hi = (0, 1) if z is None else (z, z)
                sub_lo += w * Fraction(y_lo - z_hi)
                sub_hi += w * Fraction(y_hi - z_lo)
            loco[f"drop_{drop_c}"] = {
                "n_remaining_targets": len(rem),
                "n_remaining_clusters": g - 1,
                "D": frac_rec(sub_D),
                "A": frac_rec(sub_A),
                "A_over_D": frac_rec(sub_A / sub_D if sub_D > 0 else None),
                "missingness_admissible_range": [frac_rec(sub_lo), frac_rec(sub_hi)],
                "direction": _range_dir(sub_lo, sub_hi),
            }

    return {
        "status": "COMPUTED",
        "weight_scale": "UNIT_NORMALIZED" if require_unit_weight_sum else "ORIGINAL_UNNORMALIZED_CONTRIBUTION",
        "n_targets": n,
        "n_clusters": g,
        "cross_cluster_robustness": cross_rob,
        "W_total": frac_rec(w_sum),
        "D": frac_rec(D),
        "A": frac_rec(A),
        "A_over_D": frac_rec(a_over_d),
        "missingness_admissible_range": [frac_rec(lo), frac_rec(hi)],
        "missingness_admissible_range_direction": _range_dir(lo, hi),
        "missingness_admissible_range_label": "MISSING_DATA_ADMISSIBLE_RANGE_NOT_A_CONFIDENCE_INTERVAL",
        "nine_cell_counts": counts,
        "nine_cell_weights": {k: frac_rec(weights[k]) for k in NINE_CELL_KEYS},
        "leave_one_cluster_out": loco,
    }


def compute_exact_binary_interaction(
    items: Sequence[Dict[str, Any]],
    *,
    b0_key: str = "b0", s0_key: str = "s0", b1_key: str = "b1", s1_key: str = "s1", w_key: str = "w",
) -> Dict[str, Any]:
    if not items:
        return {"status": "NO_ESTIMAND", "n_targets": 0, "D": None, "A": None, "A_over_D": None, "missingness_admissible_range": None}
    assert sum((Fraction(it[w_key]) for it in items), Fraction(0)) == Fraction(1)
    D = A = lo = hi = Fraction(0)
    n_comp = 0
    for it in items:
        w = Fraction(it[w_key])
        b0, s0, b1, s1 = it[b0_key], it[s0_key], it[b1_key], it[s1_key]
        if None not in (b0, s0, b1, s1):
            n_comp += 1
            D += w
            A += w * Fraction((s1 - b1) - (s0 - b0))
        def _lh(v: Optional[int]) -> Tuple[int, int]:
            return (0, 1) if v is None else (v, v)
        b0_l, b0_h = _lh(b0); s0_l, s0_h = _lh(s0); b1_l, b1_h = _lh(b1); s1_l, s1_h = _lh(s1)
        lo += w * Fraction(s1_l - b1_h - s0_h + b0_l)
        hi += w * Fraction(s1_h - b1_l - s0_l + b0_h)
    return {
        "status": "COMPUTED",
        "formula": "(S1 - B1) - (S0 - B0)",
        "caveat": "DESCRIPTIVE_ONLY_SIGN_NEVER_PROVES_BIOLOGICAL_SYNERGY_OR_ANTAGONISM",
        "n_targets": len(items),
        "n_complete_4arm": n_comp,
        "D": frac_rec(D), "A": frac_rec(A), "A_over_D": frac_rec(A / D if D > 0 else None),
        "missingness_admissible_range": [frac_rec(lo), frac_rec(hi)],
        "missingness_admissible_range_label": "MISSING_DATA_ADMISSIBLE_RANGE_NOT_A_CONFIDENCE_INTERVAL",
    }


def compute_three_way_common_support(
    items: Sequence[Dict[str, Any]], *, b_key: str = "b", s_key: str = "s", c_key: str = "c", w_key: str = "w"
) -> Dict[str, Any]:
    common = [it for it in items if it[b_key] is not None and it[s_key] is not None and it[c_key] is not None]
    d_sub = sum((Fraction(it[w_key]) for it in common), Fraction(0))
    if not common or d_sub == 0:
        return {"n_common_3col": 0, "D_sub": frac_rec(Fraction(0)), "status": "UNDEFINED_EMPTY_COMMON_SUPPORT", "S_minus_B": None, "C_minus_B": None, "S_minus_C": None}
    sb_a = sum((Fraction(it[w_key]) * Fraction(it[s_key] - it[b_key]) for it in common), Fraction(0))
    cb_a = sum((Fraction(it[w_key]) * Fraction(it[c_key] - it[b_key]) for it in common), Fraction(0))
    sc_a = sb_a - cb_a
    return {
        "n_common_3col": len(common), "D_sub": frac_rec(d_sub), "status": "COMPUTED",
        "unnormalized_contribution_A_sub": {"S_minus_B": frac_rec(sb_a), "C_minus_B": frac_rec(cb_a), "S_minus_C": frac_rec(sc_a)},
        "renormalized_conditional_mean_A_over_D_sub": {"S_minus_B": frac_rec(sb_a / d_sub), "C_minus_B": frac_rec(cb_a / d_sub), "S_minus_C": frac_rec(sc_a / d_sub)},
    }


def compute_metric_pair_firewall(
    units: Sequence[Dict[str, Any]],
    *,
    metric_a: str,
    metric_b: str,
    a_higher_is_better: bool = True,
    b_higher_is_better: bool = True,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Full-FP64 cross-metric firewall (`v1.0` L125-127): explicit valid unit IDs, `I_joint`, and conflict counts."""
    valid_a_ids: List[str] = []
    valid_b_ids: List[str] = []
    joint_ids: List[str] = []
    a_valid_b_missing_ids: List[str] = []
    both_imp = both_wor = a_up_b_dn = a_dn_b_up = 0

    sa = 1.0 if a_higher_is_better else -1.0
    sb = 1.0 if b_higher_is_better else -1.0

    for u in units:
        uid = str(u["unit_id"])
        va = safe_fp64_or_none(u.get(metric_a))
        vb = safe_fp64_or_none(u.get(metric_b))
        if va is not None:
            valid_a_ids.append(uid)
        if vb is not None:
            valid_b_ids.append(uid)
        if va is not None and vb is None:
            a_valid_b_missing_ids.append(uid)
        if va is not None and vb is not None:
            joint_ids.append(uid)
            ga, gb = sa * va, sb * vb
            if ga > tol and gb > tol:
                both_imp += 1
            elif ga < -tol and gb < -tol:
                both_wor += 1
            elif ga > tol and gb < -tol:
                a_up_b_dn += 1
            elif ga < -tol and gb > tol:
                a_dn_b_up += 1

    return {
        "metric_a": metric_a,
        "metric_b": metric_b,
        "n_total_units": len(units),
        "n_valid_a": len(valid_a_ids),
        "n_valid_b": len(valid_b_ids),
        "n_joint_valid": len(joint_ids),
        "n_a_valid_b_missing_UNKNOWN": len(a_valid_b_missing_ids),
        "joint_concordant_both_improved": both_imp,
        "joint_concordant_both_worsened": both_wor,
        "joint_conflict_a_improved_b_worsened": a_up_b_dn,
        "joint_conflict_a_worsened_b_improved": a_dn_b_up,
        "valid_a_unit_ids": valid_a_ids,
        "valid_b_unit_ids": valid_b_ids,
        "joint_valid_unit_ids": joint_ids,
        "a_valid_b_missing_unit_ids": a_valid_b_missing_ids,
    }


# =============================================================================
# PART 3: STRUCTURAL METRICS (UNROUNDED FP64, CANONICAL-POS 3D BP, DOCKQ V1)
# =============================================================================
def rna_tm_d0_param_set_h(L_norm: float) -> float:
    L = float(L_norm)
    assert L > 0.0
    if L <= 11.0:
        return 0.3
    if L <= 15.0:
        return 0.4
    if L <= 19.0:
        return 0.5
    if L <= 23.0:
        return 0.6
    if L < 30.0:
        return 0.7
    return float(0.6 * math.sqrt(L - 0.5) - 2.5)


def weighted_kabsch_fit(P: np.ndarray, Q: np.ndarray, weights: Optional[np.ndarray] = None, *, min_sv2_tol: float = 1e-9) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if P64.ndim != 2 or Q64.ndim != 2 or P64.shape != Q64.shape or P64.shape[1] != 3 or P64.shape[0] < 3:
        return None
    w = np.ones(P64.shape[0], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    wsum = float(w.sum())
    if not math.isfinite(wsum) or wsum <= 1e-15:
        return None
    wn = w / wsum
    mu_p = np.sum(wn[:, None] * P64, axis=0)
    mu_q = np.sum(wn[:, None] * Q64, axis=0)
    Pc = P64 - mu_p[None, :]
    Qc = Q64 - mu_q[None, :]
    sw = np.sqrt(wn)[:, None]
    if np.linalg.svd(Pc * sw, compute_uv=False)[1] <= min_sv2_tol or np.linalg.svd(Qc * sw, compute_uv=False)[1] <= min_sv2_tol:
        return None
    H = (Pc * wn[:, None]).T @ Qc
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3, dtype=np.float64)
    if float(np.linalg.det(Vt.T @ U.T)) < 0.0:
        D[2, 2] = -1.0
    R = Vt.T @ D @ U.T
    t = mu_q - (R @ mu_p)
    return R, t


def kabsch_rmsd_fp64(P: np.ndarray, Q: np.ndarray) -> Optional[float]:
    fit = weighted_kabsch_fit(P, Q)
    if fit is None:
        return None
    R, t = fit
    diff = (np.asarray(P, dtype=np.float64) @ R.T + t[None, :]) - np.asarray(Q, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def compute_rna_tm_score_fixed_corr(pred_pts: np.ndarray, nat_pts: np.ndarray, L_norm: float) -> Optional[float]:
    P = np.asarray(pred_pts, dtype=np.float64)
    Q = np.asarray(nat_pts, dtype=np.float64)
    n = int(P.shape[0])
    if n < 4 or Q.shape != (n, 3) or L_norm <= 0:
        return None
    d0 = rna_tm_d0_param_set_h(L_norm)
    d0_search = min(8.0, max(4.5, d0))
    frag_lens: List[int] = []
    for Lf in (n, n // 2, n // 4, n // 8, 12, 8, 4):
        cl = min(n, max(4, int(Lf)))
        if cl not in frag_lens:
            frag_lens.append(cl)
    best_tm = -1.0
    for Lf in frag_lens:
        for start in range(0, n - Lf + 1):
            fit0 = weighted_kabsch_fit(P[start : start + Lf], Q[start : start + Lf])
            if fit0 is None:
                continue
            R, t = fit0
            diff = (P @ R.T + t[None, :]) - Q
            s2 = np.sum(diff * diff, axis=-1)
            tm = float(np.sum(1.0 / (1.0 + s2 / (d0 * d0))) / float(L_norm))
            if tm > best_tm:
                best_tm = tm
            d_cut = d0_search
            for _ in range(12):
                inliers = np.nonzero(s2 <= (d_cut * d_cut))[0]
                if inliers.size >= 3:
                    cand = weighted_kabsch_fit(P[inliers], Q[inliers])
                    if cand is not None:
                        R, t = cand
                        diff = (P @ R.T + t[None, :]) - Q
                        s2 = np.sum(diff * diff, axis=-1)
                        tm = float(np.sum(1.0 / (1.0 + s2 / (d0 * d0))) / float(L_norm))
                        if tm > best_tm:
                            best_tm = tm
                        break
                d_cut += 0.5
            for _ in range(25):
                w = 1.0 / np.square(1.0 + s2 / (d0 * d0))
                cand = weighted_kabsch_fit(P, Q, weights=w)
                if cand is None:
                    break
                R2, t2 = cand
                diff2 = (P @ R2.T + t2[None, :]) - Q
                s2_new = np.sum(diff2 * diff2, axis=-1)
                tm_new = float(np.sum(1.0 / (1.0 + s2_new / (d0 * d0))) / float(L_norm))
                if tm_new > best_tm:
                    best_tm = tm_new
                if tm_new - tm <= 1e-10:
                    break
                tm, s2 = tm_new, s2_new
    return best_tm if best_tm >= 0.0 else None


def compute_lddt_pair(pred_pts: np.ndarray, nat_pts: np.ndarray, cutoff: float = 15.0) -> Optional[float]:
    P = np.asarray(pred_pts, dtype=np.float64)
    Q = np.asarray(nat_pts, dtype=np.float64)
    n = int(P.shape[0])
    if n < 2 or Q.shape != (n, 3):
        return None
    d_nat = np.linalg.norm(Q[:, None, :] - Q[None, :, :], axis=-1)
    d_pred = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    mask = (d_nat > 0.0) & (d_nat < cutoff)
    np.fill_diagonal(mask, False)
    if not np.any(mask):
        return None
    err = np.abs(d_pred[mask] - d_nat[mask])
    return float(0.25 * (np.mean(err < 0.5) + np.mean(err < 1.0) + np.mean(err < 2.0) + np.mean(err < 4.0)))


def extract_3d_canonical_base_pairs(
    rna_residues: Sequence[Dict[str, Any]],
    *,
    hbond_cutoff_A: float = 3.5,
    c1_min_A: float = 8.0,
    c1_max_A: float = 13.0,
    min_seq_sep: int = 4,
) -> Set[Tuple[int, int]]:
    """Uses TRUE canonical residue positions `pos` (NEVER dense renumbered indices, §246.4!)."""
    n = len(rna_residues)
    cands: List[Tuple[int, float, int, int]] = []
    for a in range(n):
        ra = rna_residues[a]
        ba = ra["base"]
        if ba not in ("A", "C", "G", "U") or "C1'" not in ra["atoms"]:
            continue
        c1a = ra["atoms"]["C1'"]
        for b in range(a + 1, n):
            rb = rna_residues[b]
            if abs(int(rb["pos"]) - int(ra["pos"])) < min_seq_sep:
                continue
            bb = rb["base"]
            hb_list = CANONICAL_BP_HBONDS.get((ba, bb))
            if hb_list is None or "C1'" not in rb["atoms"]:
                continue
            d_c1 = float(np.linalg.norm(c1a - rb["atoms"]["C1'"]))
            if not (c1_min_A <= d_c1 <= c1_max_A):
                continue
            dists = []
            for an1, an2 in hb_list:
                if an1 in ra["atoms"] and an2 in rb["atoms"]:
                    d = float(np.linalg.norm(ra["atoms"][an1] - rb["atoms"][an2]))
                    if d <= hbond_cutoff_A:
                        dists.append(d)
            if len(dists) >= 2:
                cands.append((-len(dists), float(np.mean(dists)), int(ra["pos"]), int(rb["pos"])))
    cands.sort()
    used: Set[int] = set()
    pairs: Set[Tuple[int, int]] = set()
    for _, _, p1, p2 in cands:
        if p1 in used or p2 in used:
            continue
        used.add(p1)
        used.add(p2)
        pairs.add((min(p1, p2), max(p1, p2)))
    return pairs


def compute_bp_f1(nat_bps: Set[Tuple[int, int]], pred_bps: Set[Tuple[int, int]]) -> Dict[str, Any]:
    n_nat = len(nat_bps)
    n_pred = len(pred_bps)
    tp = len(nat_bps & pred_bps)
    if n_nat == 0:
        return {"status": "UNDEFINED_ZERO_NATIVE_BP", "nat_bp_count": 0, "pred_bp_count": n_pred, "tp": 0, "precision": None, "recall": None, "f1": None}
    prec = (tp / n_pred) if n_pred > 0 else 0.0
    rec = tp / n_nat
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"status": "COMPUTED", "nat_bp_count": n_nat, "pred_bp_count": n_pred, "tp": tp, "precision": prec, "recall": rec, "f1": f1}


def parse_cif_mod_parent_and_revisions_strict(cif_path: Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Strict non-swallowing mmCIF header/revision/modified-residue/title/entity_poly parser (§248.2 #1 + §253)."""
    doc = gemmi.cif.read(str(cif_path))
    blk = doc.sole_block()
    eid = blk.find_value("_entry.id")
    t_title_raw = blk.find_value("_struct.title")
    title_norm = ""
    if t_title_raw:
        s_t = gemmi.cif.as_string(t_title_raw).strip()
        if s_t not in (".", "?"):
            title_norm = " ".join(s_t.split())
    ep_set: Set[Tuple[str, str]] = set()
    t_ep = blk.find("_entity_poly.", ["type", "pdbx_seq_one_letter_code_can"])
    for row in t_ep:
        pt = gemmi.cif.as_string(row[0]).strip()
        sq = "".join(gemmi.cif.as_string(row[1]).split()).upper()
        if pt and sq and pt not in (".", "?") and sq not in (".", "?"):
            ep_set.add((pt, sq))
    entity_poly_unique = [[pt, sq] for pt, sq in sorted(ep_set)]

    rev_rows = []
    t_rev = blk.find("_pdbx_audit_revision_history.", ["ordinal", "revision_date", "major_revision", "minor_revision"])
    for row in t_rev:
        rev_rows.append({
            "ordinal": int(row[0].strip()),
            "revision_date": row[1].strip().strip("'\""),
            "major": int(row[2].strip()),
            "minor": int(row[3].strip()),
        })
    rev_rows.sort(key=lambda r: r["ordinal"])
    parent_map: Dict[str, str] = {}
    t_cc = blk.find("_chem_comp.", ["id", "mon_nstd_parent_comp_id"])
    for row in t_cc:
        cid = row[0].strip().strip("'\"").upper()
        par = row[1].strip().strip("'\"").upper()
        if cid and par and par not in (".", "?"):
            parent_map[cid] = par.split(",")[0].strip()
    t_mr = blk.find("_pdbx_struct_mod_residue.", ["label_comp_id", "parent_comp_id"])
    for row in t_mr:
        cid = row[0].strip().strip("'\"").upper()
        par = row[1].strip().strip("'\"").upper()
        if cid and par and par not in (".", "?") and cid not in parent_map:
            parent_map[cid] = par.split(",")[0].strip()
    return parent_map, {
        "entry_id": None if not eid else eid.strip().strip("'\"").upper(),
        "block_name": str(blk.name).strip().upper(),
        "title_norm": title_norm,
        "entity_poly_unique": entity_poly_unique,
        "revisions": rev_rows,
    }


def verify_cif_revision_binding_strict(
    rev_meta: Dict[str, Any],
    *,
    expected_pdb_id: str,
    expected_revision_binding: Sequence[Any],
    asm1_rev_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Enforces actual entry-ID, revision-date, and (major, minor) binding gate against Gate 1 `revision_binding`
    (`[status, initial_release_utc, latest_rev_utc, major, minor]`) — fails closed on missing or drifted version.
    Handles official RCSB `-assembly1.cif.gz` placeholder `_entry.id == 'XXXX'` ONLY when BOTH normalized
    `_struct.title` AND unique `_entity_poly` `(type, canonical_seq)` set match authoritative `<PDB>.cif.gz` exactly."""
    exp_id = expected_pdb_id.strip().upper()
    obs_id = rev_meta.get("entry_id")
    if obs_id != exp_id:
        raise RuntimeError(f"ERR_CIF_ENTRY_ID_MISMATCH_OBS_{obs_id}_EXP_{exp_id}")

    verification_basis = "AUTHORITATIVE_ENTRY_CIF_ONLY"
    asm_id_raw = None
    asm_title_matched: Optional[bool] = None
    asm_ep_matched: Optional[bool] = None
    if asm1_rev_meta is not None:
        asm_id_raw = asm1_rev_meta.get("entry_id")
        if asm_id_raw == exp_id:
            verification_basis = "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_ENTRY_ID_MATCH"
        elif asm_id_raw == "XXXX":
            e_title = str(rev_meta.get("title_norm") or "")
            a_title = str(asm1_rev_meta.get("title_norm") or "")
            if not e_title or not a_title or e_title != a_title:
                raise RuntimeError(f"ERR_ASM1_XXXX_TITLE_MISMATCH_{exp_id}")
            asm_title_matched = True
            e_ep = rev_meta.get("entity_poly_unique") or []
            a_ep = asm1_rev_meta.get("entity_poly_unique") or []
            if not e_ep or not a_ep or e_ep != a_ep:
                raise RuntimeError(f"ERR_ASM1_XXXX_ENTITY_POLY_MISMATCH_{exp_id}")
            asm_ep_matched = True
            verification_basis = "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_XXXX_TITLE_AND_ENTITY_POLY_EXACT_MATCH"
        else:
            raise RuntimeError(f"ERR_ASM1_ENTRY_ID_MISMATCH_OBS_{asm_id_raw}_EXP_{exp_id}")

    revs = rev_meta.get("revisions", [])
    if not revs:
        raise RuntimeError(f"ERR_MISSING_REVISION_HISTORY_{exp_id}")
    if asm1_rev_meta is not None and asm1_rev_meta.get("revisions"):
        if asm1_rev_meta["revisions"] != revs:
            raise RuntimeError(f"ERR_ASM1_VS_ENTRY_REVISION_DRIFT_{exp_id}")

    exp_init_date = str(expected_revision_binding[1])[:10]
    exp_latest_date = str(expected_revision_binding[2])[:10]
    exp_major = int(expected_revision_binding[3])
    exp_minor = int(expected_revision_binding[4])

    init_rev = revs[0]
    latest_rev = revs[-1]
    obs_init_date = str(init_rev["revision_date"])[:10]
    obs_latest_date = str(latest_rev["revision_date"])[:10]
    obs_major = int(latest_rev["major"])
    obs_minor = int(latest_rev["minor"])

    if (obs_init_date, obs_latest_date, obs_major, obs_minor) != (exp_init_date, exp_latest_date, exp_major, exp_minor):
        raise RuntimeError(
            f"ERR_REVISION_BINDING_MISMATCH_{exp_id}_OBS_{(obs_init_date, obs_latest_date, obs_major, obs_minor)}"
            f"_EXP_{(exp_init_date, exp_latest_date, exp_major, exp_minor)}"
        )
    return {
        "revision_binding_verified": True,
        "entry_id": obs_id,
        "asm1_entry_id_raw": asm_id_raw,
        "asm1_title_exact_match": asm_title_matched,
        "asm1_entity_poly_exact_match": asm_ep_matched,
        "initial_date": obs_init_date,
        "latest_revision_date": obs_latest_date,
        "major_revision": obs_major,
        "minor_revision": obs_minor,
        "asm1_had_revision_rows": bool(asm1_rev_meta and asm1_rev_meta.get("revisions")),
        "verification_basis": verification_basis,
    }


def _canonicalize_polymer_resname(rn_raw: str, cif_parent_map: Dict[str, str]) -> Optional[Tuple[str, str, str]]:
    rn = rn_raw.strip().upper()
    if rn in RNA_RESNAMES:
        c1 = RNA_NORM_1[rn]
        return c1, "RNA", c1
    if rn in AA3_TO_1:
        c1 = AA3_TO_1[rn]
        return AA1_TO_3.get(c1, rn), "PROT", c1
    par = cif_parent_map.get(rn)
    if par:
        if par in RNA_RESNAMES:
            c1 = RNA_NORM_1[par]
            return c1, "RNA", c1
        if par in AA3_TO_1:
            c1 = AA3_TO_1[par]
            return AA1_TO_3.get(c1, par), "PROT", c1
    ri = gemmi.find_tabulated_residue(rn)
    if ri.found():
        olc = ri.one_letter_code.upper()
        if ri.kind == gemmi.ResidueKind.RNA and olc in ("A", "C", "G", "U"):
            return olc, "RNA", olc
        if ri.kind == gemmi.ResidueKind.AA and olc in AA1_TO_3:
            return AA1_TO_3[olc], "PROT", olc
    return None


def write_clean_native_ba1_cif(asm1_cif_gz: Path, dst_cif: Path, *, extra_parent_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Extracts clean heavy-atom polymer chains from official RCSB BA1 mmCIF, authoritatively mapping modified
    residues, preserving exact original `label_seq` (1-based `_entity_poly_seq` positions, §248.2 #3!), and
    explicitly logging any unmapped polymer residues."""
    cif_parent_map, rev_meta = parse_cif_mod_parent_and_revisions_strict(asm1_cif_gz)
    if extra_parent_map:
        for k, v in extra_parent_map.items():
            cif_parent_map.setdefault(k, v)
    st = gemmi.read_structure(str(asm1_cif_gz))
    m0 = st[0]
    out_st = gemmi.Structure()
    out_st.name = st.name
    out_m = gemmi.Model("1")
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    c_idx = 0
    chain_meta: List[Dict[str, Any]] = []
    mod_mapped_counts: Dict[str, int] = {}
    unmapped_polymer_residues: List[Dict[str, Any]] = []

    for ch in m0:
        poly_res = []
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            mapped = _canonicalize_polymer_resname(res.name, cif_parent_map)
            if mapped is None:
                unmapped_polymer_residues.append({"orig_chain": ch.name, "seqid": str(res.seqid), "resname": res.name.strip()})
            else:
                poly_res.append((res, mapped))
        if not poly_res:
            continue
        cid = alphabet[c_idx]
        c_idx += 1
        poly_ch = gemmi.Chain(cid)
        lseq = 0
        seq_chars = []
        src_seqids = []
        orig_label_seqs: List[Optional[int]] = []
        rtypes = set()
        for res, (std_rn, rtype, c1) in poly_res:
            orig_rn = res.name.strip().upper()
            if orig_rn != std_rn:
                key_m = f"{orig_rn}->{std_rn}"
                mod_mapped_counts[key_m] = mod_mapped_counts.get(key_m, 0) + 1
            r2 = gemmi.Residue()
            r2.name = std_rn
            r2.subchain = cid
            r2.entity_type = gemmi.EntityType.Polymer
            seen: Set[str] = set()
            for at in res:
                if at.element == gemmi.Element("H") or at.name.strip() in seen:
                    continue
                seen.add(at.name.strip())
                a2 = at.clone()
                a2.altloc = "\0"
                r2.add_atom(a2)
            if len(r2) > 0:
                lseq += 1
                r2.seqid = gemmi.SeqId(lseq, " ")
                r2.label_seq = lseq
                rtypes.add(rtype)
                seq_chars.append(c1)
                src_seqids.append(str(res.seqid))
                ol = res.label_seq
                orig_label_seqs.append(int(ol) if (ol is not None and int(ol) > 0) else None)
                poly_ch.add_residue(r2)
        if len(poly_ch) > 0:
            out_m.add_chain(poly_ch)
            chain_meta.append({
                "orig_chain": ch.name, "clean_chain": cid, "type": "RNA" if rtypes == {"RNA"} else "PROT",
                "n_resolved_res": len(poly_ch), "resolved_seq": "".join(seq_chars),
                "first_src_seqid": src_seqids[0], "last_src_seqid": src_seqids[-1],
                "orig_label_seqs": orig_label_seqs,
            })
    out_st.add_model(out_m)
    out_st.setup_entities()
    out_st.assign_serial_numbers()
    out_st.make_mmcif_document().write_file(str(dst_cif))
    return {
        "n_polymer_chains": len(chain_meta),
        "cif_revision_meta": rev_meta,
        "modified_residues_mapped": dict(sorted(mod_mapped_counts.items())),
        "unmapped_polymer_residues": unmapped_polymer_residues,
        "chains": chain_meta,
    }


def resolve_exact_canonical_positions_from_label_seq(
    resolved_seq: str,
    orig_label_seqs: Sequence[Optional[int]],
    canonical_seq: str,
) -> Tuple[str, Optional[List[int]]]:
    """Resolves TRUE 0-based canonical positions strictly from original mmCIF `label_seq_id` (`1..L_canon`)
    without ambiguous sequence re-alignment (§248.2 #3). Returns `(status, positions_0based_or_None)`."""
    if len(resolved_seq) != len(orig_label_seqs) or len(resolved_seq) == 0:
        return "AMBIGUOUS_UNRECOVERABLE", None
    L = len(canonical_seq)
    pos0: List[int] = []
    prev = -1
    for ch, lseq in zip(resolved_seq, orig_label_seqs):
        if lseq is None or type(lseq) is not int or lseq < 1 or lseq > L:
            return "AMBIGUOUS_UNRECOVERABLE", None
        p = lseq - 1
        if p <= prev:
            return "AMBIGUOUS_UNRECOVERABLE", None
        if canonical_seq[p] != ch:
            return "AMBIGUOUS_UNRECOVERABLE", None
        pos0.append(p)
        prev = p
    return "EXACT_FROM_LABEL_SEQ_ID", pos0


def verify_bijective_ba1_chain_assignment(
    nat_chains: Dict[str, Dict[str, Any]],
    mv_entities: Sequence[Dict[str, Any]],
    *,
    min_identity: float = 0.90,
) -> Dict[str, Any]:
    """Verifies exact 1-to-1 copy-matched bijection between observed native BA1 chains and expected
    `(entity, copy_idx)` slots from `blind_model_view_v4` (§246.4)."""
    expected_slots: List[Tuple[str, str, str]] = []  # (slot_id, type, canonical_seq)
    for e_idx, e in enumerate(mv_entities, start=1):
        ptype = "PROT" if e["norm_poly_type"] == "proteinChain" else "RNA"
        for cp in range(1, int(e["ba1_copies"]) + 1):
            expected_slots.append((f"E{e_idx}_copy{cp}", ptype, str(e["canonical_seq"])))

    obs_names = sorted(nat_chains.keys())
    if len(obs_names) != len(expected_slots):
        raise RuntimeError(f"ERR_BA1_CHAIN_COUNT_OBS_{len(obs_names)}_EXP_{len(expected_slots)}")

    # Compute pairwise compatibility matrix & find maximum-identity exact bijection via recursive matching
    # (N chains <= 8 in Card #5, so exact search is instantaneous!)
    compat: List[List[Tuple[float, int]]] = []
    for cname in obs_names:
        cinfo = nat_chains[cname]
        row_c = []
        for s_i, (_, stype, sseq) in enumerate(expected_slots):
            if cinfo["type"] != stype:
                continue
            aln = gemmi.align_string_sequences(list(cinfo["seq"]), list(sseq), [])
            id_frac = float(aln.calculate_identity(1)) / 100.0
            if id_frac >= min_identity:
                row_c.append((id_frac, s_i))
        row_c.sort(reverse=True)
        compat.append(row_c)

    best_assign: Optional[Tuple[float, List[Tuple[str, str, float]]]] = None
    used_slots: Set[int] = set()
    cur_list: List[Tuple[str, str, float]] = []

    def _dfs(idx: int, score_sum: float) -> None:
        nonlocal best_assign
        if idx == len(obs_names):
            if best_assign is None or score_sum > best_assign[0]:
                best_assign = (score_sum, list(cur_list))
            return
        for id_f, s_i in compat[idx]:
            if s_i in used_slots:
                continue
            used_slots.add(s_i)
            cur_list.append((obs_names[idx], expected_slots[s_i][0], id_f))
            _dfs(idx + 1, score_sum + id_f)
            cur_list.pop()
            used_slots.remove(s_i)

    _dfs(0, 0.0)
    if best_assign is None:
        raise RuntimeError("ERR_NO_BIJECTIVE_BA1_CHAIN_MATCH_TO_BLIND_MODEL_VIEW")
    return {
        "bijective_match_verified": True,
        "assignments": {cn: {"expected_slot": sl, "resolved_seq_identity": id_f, "canonical_seq": dict((s[0], s[2]) for s in expected_slots)[sl]} for cn, sl, id_f in best_assign[1]},
    }


def extract_polymer_chains_from_cif(cif_path: Path) -> Dict[str, Dict[str, Any]]:
    st = gemmi.read_structure(str(cif_path))
    m0 = st[0]
    chains: Dict[str, Dict[str, Any]] = {}
    for ch in m0:
        res_list = []
        for res in ch:
            rn = res.name.strip().upper()
            if rn in RNA_RESNAMES:
                rtype, code1 = "RNA", RNA_NORM_1[rn]
            elif rn in AA3_TO_1:
                rtype, code1 = "PROT", AA3_TO_1[rn]
            else:
                continue
            amap: Dict[str, np.ndarray] = {}
            for at in res:
                if at.element == gemmi.Element("H"):
                    continue
                an = at.name.strip()
                if an not in amap:
                    amap[an] = np.array([float(at.pos.x), float(at.pos.y), float(at.pos.z)], dtype=np.float64)
            if amap:
                res_list.append({"resname": rn, "code1": code1, "rtype": rtype, "label_seq": int(res.seqid.num), "atoms": amap})
        if not res_list:
            continue
        rtypes = {r["rtype"] for r in res_list}
        ctype = "RNA" if rtypes == {"RNA"} else ("PROT" if rtypes == {"PROT"} else "MIXED")
        chains[ch.name] = {"type": ctype, "seq": "".join(r["code1"] for r in res_list), "residues": res_list}
    return chains


def compute_fold_metrics_given_directed_chain_map(
    pred_chains: Dict[str, Dict[str, Any]],
    nat_chains: Dict[str, Dict[str, Any]],
    native_to_pred_chain_map: Dict[str, str],
    *,
    nat_canon_pos_by_chain: Optional[Dict[str, Optional[List[int]]]] = None,
) -> Dict[str, Any]:
    """Full-FP64 RNA & Protein fold metrics using explicit `native -> pred` chain mapping.
    For 3D native BP (`|j - i| >= 4`), uses STRICT original `label_seq_id`-derived 0-based canonical positions
    `nat_canon_pos_by_chain[nc_id]` (ZERO sequence re-alignment ambiguity on repeated residues like ACGUU!);
    if unrecoverable/ambiguous, marks `rna_native_3d_bp = UNKNOWN_AMBIGUOUS_CANONICAL_POS` (§248.2 #3)."""
    p_rmsds, p_lddts = [], []
    r_c4_rmsds, r_c1_rmsds, r_tm_c3, r_tm_c1, r_lddt_c1 = [], [], [], [], []
    tot_nat_bp = tot_pred_bp = tot_tp_bp = 0
    any_rna_bp_ambiguous = False

    for nc_id, pc_id in sorted(native_to_pred_chain_map.items()):
        if nc_id not in nat_chains or pc_id not in pred_chains:
            continue
        nc, pc = nat_chains[nc_id], pred_chains[pc_id]
        if nc["type"] != pc["type"]:
            continue

        cpos_list = None if nat_canon_pos_by_chain is None else nat_canon_pos_by_chain.get(nc_id)
        if cpos_list is not None and len(cpos_list) == len(nc["residues"]) and all(0 <= p < len(pc["residues"]) for p in cpos_list):
            aligned_pairs = [(a_i, p) for a_i, p in enumerate(cpos_list)]
            pos_is_exact = True
        else:
            pos_is_exact = False
            ns = [r["code1"] for r in nc["residues"]]
            ps = [r["code1"] for r in pc["residues"]]
            aln = gemmi.align_string_sequences(ns, ps, [])
            ni = pi = 0
            aligned_pairs = []
            for num_s, op in re.findall(r"(\d+)([MID])", aln.cigar_str()):
                ln = int(num_s)
                if op == "M":
                    for _ in range(ln):
                        if ni < len(ns) and pi < len(ps):
                            aligned_pairs.append((ni, pi))
                        ni += 1
                        pi += 1
                elif op == "I":
                    ni += ln
                elif op == "D":
                    pi += ln

        if nc["type"] == "PROT":
            n_ca, p_ca = [], []
            for a_i, b_i in aligned_pairs:
                na, pa = nc["residues"][a_i]["atoms"], pc["residues"][b_i]["atoms"]
                if "CA" in na and "CA" in pa:
                    n_ca.append(na["CA"])
                    p_ca.append(pa["CA"])
            if len(n_ca) >= 4:
                rm = kabsch_rmsd_fp64(np.array(p_ca), np.array(n_ca))
                ld = compute_lddt_pair(np.array(p_ca), np.array(n_ca))
                if rm is not None:
                    p_rmsds.append(rm)
                if ld is not None:
                    p_lddts.append(ld)
        elif nc["type"] == "RNA":
            L_nat = len(nc["residues"])
            for aname, rmsd_bag, tm_bag, lddt_bag in (
                ("C4'", r_c4_rmsds, None, None),
                ("C1'", r_c1_rmsds, r_tm_c1, r_lddt_c1),
                ("C3'", None, r_tm_c3, None),
            ):
                n_pts, p_pts = [], []
                for a_i, b_i in aligned_pairs:
                    na, pa = nc["residues"][a_i]["atoms"], pc["residues"][b_i]["atoms"]
                    if aname in na and aname in pa:
                        n_pts.append(na[aname])
                        p_pts.append(pa[aname])
                if len(n_pts) >= 4:
                    P_arr, Q_arr = np.array(p_pts), np.array(n_pts)
                    if rmsd_bag is not None:
                        rm = kabsch_rmsd_fp64(P_arr, Q_arr)
                        if rm is not None:
                            rmsd_bag.append(rm)
                    if tm_bag is not None:
                        tm = compute_rna_tm_score_fixed_corr(P_arr, Q_arr, L_norm=float(L_nat))
                        if tm is not None:
                            tm_bag.append(tm)
                    if lddt_bag is not None:
                        ld = compute_lddt_pair(P_arr, Q_arr)
                        if ld is not None:
                            lddt_bag.append(ld)

            if not pos_is_exact:
                any_rna_bp_ambiguous = True
            else:
                nat_res_aln = [{"pos": b_i, "base": nc["residues"][a_i]["code1"], "atoms": nc["residues"][a_i]["atoms"]} for a_i, b_i in aligned_pairs]
                pred_res_aln = [{"pos": b_i, "base": pc["residues"][b_i]["code1"], "atoms": pc["residues"][b_i]["atoms"]} for _, b_i in aligned_pairs]
                nbps = extract_3d_canonical_base_pairs(nat_res_aln)
                pbps = extract_3d_canonical_base_pairs(pred_res_aln)
                tot_nat_bp += len(nbps)
                tot_pred_bp += len(pbps)
                tot_tp_bp += len(nbps & pbps)

    if any_rna_bp_ambiguous:
        bp_summary = {"status": "UNKNOWN_AMBIGUOUS_CANONICAL_POS", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None}
    elif tot_nat_bp == 0:
        bp_summary = {"status": "UNDEFINED_ZERO_NATIVE_BP", "nat_bp_count": 0, "pred_bp_count": tot_pred_bp, "tp": 0, "precision": None, "recall": None, "f1": None}
    else:
        prec = (tot_tp_bp / tot_pred_bp) if tot_pred_bp > 0 else 0.0
        rec = tot_tp_bp / tot_nat_bp
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        bp_summary = {"status": "COMPUTED", "nat_bp_count": tot_nat_bp, "pred_bp_count": tot_pred_bp, "tp": tot_tp_bp, "precision": prec, "recall": rec, "f1": f1}

    return {
        "prot_ca_rmsd_A": float(np.mean(p_rmsds)) if p_rmsds else None,
        "prot_lddt_ca": float(np.mean(p_lddts)) if p_lddts else None,
        "rna_c4p_rmsd_A": float(np.mean(r_c4_rmsds)) if r_c4_rmsds else None,
        "rna_c1p_rmsd_A": float(np.mean(r_c1_rmsds)) if r_c1_rmsds else None,
        "rna_tm_c3p_lnat": float(np.mean(r_tm_c3)) if r_tm_c3 else None,
        "rna_tm_c1p_lnat": float(np.mean(r_tm_c1)) if r_tm_c1 else None,
        "rna_lddt_c1p": float(np.mean(r_lddt_c1)) if r_lddt_c1 else None,
        "rna_native_3d_bp": bp_summary,
    }


def write_pred_cif_from_pt(xyz: np.ndarray, pt: Dict[str, Any], dst_cif: Path) -> None:
    st = gemmi.Structure()
    st.name = "PRED"
    model = gemmi.Model("1")
    a2t = pt["atom_to_token_idx"].numpy()
    asym_tok = pt["asym_id"].numpy()
    res_tok = pt["residue_index"].numpy()
    is_prot = pt["is_prot_atom"].numpy().astype(bool)
    is_rna = pt["is_rna_atom"].numpy().astype(bool)
    atom_names, res_names, elements = pt["atom_names"], pt["res_names"], pt["elements"]

    uniq_a = sorted(set(int(x) for x in asym_tok.tolist()))
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    cid_map = {u: alphabet[k] for k, u in enumerate(uniq_a)}

    chains: Dict[str, gemmi.Chain] = {}
    residues: Dict[Tuple[str, int], gemmi.Residue] = {}
    res_order: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    for ai in range(len(atom_names)):
        if not (is_prot[ai] or is_rna[ai]):
            continue
        ti = int(a2t[ai])
        cid = cid_map[int(asym_tok[ti])]
        if cid not in chains:
            chains[cid] = gemmi.Chain(cid)
        rseq = int(res_tok[ti])
        rkey = (cid, rseq)
        if rkey not in residues:
            res = gemmi.Residue()
            res.name = str(res_names[ai]).strip()
            res.seqid = gemmi.SeqId(rseq, " ")
            res.subchain = cid
            res.label_seq = rseq
            res.entity_type = gemmi.EntityType.Polymer
            residues[rkey] = res
            res_order[cid].append(rkey)
        at = gemmi.Atom()
        at.name = str(atom_names[ai]).strip()
        at.element = gemmi.Element(str(elements[ai]).strip() or "C")
        at.pos = gemmi.Position(float(xyz[ai, 0]), float(xyz[ai, 1]), float(xyz[ai, 2]))
        at.occ = 1.0
        at.b_iso = 20.0
        residues[rkey].add_atom(at)

    for cid in sorted(chains.keys()):
        for rkey in res_order[cid]:
            chains[cid].add_residue(residues[rkey])
        model.add_chain(chains[cid])
    st.add_model(model)
    st.setup_entities()
    st.assign_serial_numbers()
    st.make_mmcif_document().write_file(str(dst_cif))


def run_dockq_full_iface_batch(native_cif: Path, pred_items: List[Dict[str, str]], *, _test_stub_self_nan_iface: Optional[str] = None) -> Dict[str, Any]:
    assert sha256_file(PINNED_DOCKQ_WORKER) == PINNED_DOCKQ_WORKER_SHA, "Companion DockQ worker v2 SHA mismatch!"
    req: Dict[str, Any] = {"native_cif": str(native_cif), "pred_cifs": pred_items}
    if _test_stub_self_nan_iface is not None:
        req["_test_stub_self_nan_iface"] = _test_stub_self_nan_iface
    payload = json.dumps(req, allow_nan=False)
    r = subprocess.run([DOCKQ_PY, str(PINNED_DOCKQ_WORKER)], input=payload, text=True, capture_output=True, check=True)
    return json_loads_strict(r.stdout)


# =============================================================================
# PART 4: PRODUCTION STATISTICAL AGGREGATION (SHARED BY SYNTHETIC & REAL RUNS!)
# =============================================================================
def assemble_prelocked_statistical_report(
    cohort: Dict[str, Any],
    per_target_eval: Dict[str, Any],
    *,
    meta_block: Dict[str, Any],
) -> Dict[str, Any]:
    """Exact production aggregation path (`§246.3 #1` + `§246.4` — exercised in synthetic_unit_test too!)."""
    tids_all: List[str] = cohort["tids_sorted"]
    pdb_to_cl: Dict[str, str] = cohort["pdb_to_cluster"]
    pdb_to_w_ce: Dict[str, Fraction] = cohort["pdb_to_w_ce"]
    low_cov_tids: List[str] = cohort["low_cov_tids_dedup_lt10"]
    high_cov_tids: List[str] = cohort["high_cov_tids_dedup_ge10"]

    def _build_contrast(arm_z: str, arm_y: str, field: str, subset_tids: Optional[List[str]] = None) -> Dict[str, Any]:
        use_tids = tids_all if subset_tids is None else subset_tids
        is_full = (len(use_tids) == len(tids_all))
        raw_ce = []
        raw_te = []
        for tid in use_tids:
            rec = per_target_eval[tid]
            pdb = rec["pdb_id"]
            cl = pdb_to_cl[pdb]
            raw_ce.append({"tid": tid, "cluster": cl, "w": pdb_to_w_ce[pdb], "z": rec["arms"][arm_z][field], "y": rec["arms"][arm_y][field]})
            raw_te.append({"tid": tid, "cluster": cl, "w": Fraction(1, len(tids_all)), "z": rec["arms"][arm_z][field], "y": rec["arms"][arm_y][field]})
        w_ce_tot = sum((r["w"] for r in raw_ce), Fraction(0))
        w_te_tot = sum((r["w"] for r in raw_te), Fraction(0))
        if is_full:
            return {
                "contrast": f"{arm_y} vs {arm_z}", "endpoint_field": field, "subset_scope": "FULL_COHORT",
                "cluster_equal": compute_exact_binary_contrast(raw_ce, require_unit_weight_sum=True),
                "target_equal": compute_exact_binary_contrast(raw_te, require_unit_weight_sum=True),
            }
        # For any proper subgroup: report BOTH original-cohort contribution AND conditional renormalized (§246.4!)
        norm_ce = [{**r, "w": r["w"] / w_ce_tot} for r in raw_ce] if w_ce_tot > 0 else []
        norm_te = [{**r, "w": r["w"] / w_te_tot} for r in raw_te] if w_te_tot > 0 else []
        return {
            "contrast": f"{arm_y} vs {arm_z}", "endpoint_field": field,
            "subset_scope": f"PROPER_SUBGROUP_N_{len(use_tids)}",
            "subset_tids": list(use_tids),
            "original_cohort_contribution": {
                "cluster_equal": compute_exact_binary_contrast(raw_ce, require_unit_weight_sum=False),
                "target_equal": compute_exact_binary_contrast(raw_te, require_unit_weight_sum=False),
            },
            "conditional_within_subgroup_renormalized": {
                "cluster_equal": compute_exact_binary_contrast(norm_ce, require_unit_weight_sum=True),
                "target_equal": compute_exact_binary_contrast(norm_te, require_unit_weight_sum=True),
            },
        }

    def _build_interaction(field: str) -> Dict[str, Any]:
        ce_items, te_items = [], []
        for tid in tids_all:
            rec = per_target_eval[tid]
            pdb = rec["pdb_id"]
            row = {"tid": tid, "cluster": pdb_to_cl[pdb], "b0": rec["arms"]["M0_OFF"][field], "s0": rec["arms"]["M0_Seq2D"][field], "b1": rec["arms"]["M1_OFF"][field], "s1": rec["arms"]["M1_Seq2D"][field]}
            ce_items.append({**row, "w": pdb_to_w_ce[pdb]})
            te_items.append({**row, "w": Fraction(1, len(tids_all))})
        return {
            "endpoint_field": field,
            "cluster_equal": compute_exact_binary_interaction(ce_items),
            "target_equal": compute_exact_binary_interaction(te_items),
        }

    def _base_band(arm_y: str, field: str) -> Dict[str, Any]:
        bands: Dict[str, Dict[str, Any]] = {
            "base_0": {"n": 0, "y_0": 0, "y_1": 0, "y_missing": 0, "tids": []},
            "base_1": {"n": 0, "y_0": 0, "y_1": 0, "y_missing": 0, "tids": []},
            "base_missing": {"n": 0, "y_0": 0, "y_1": 0, "y_missing": 0, "tids": []},
        }
        for tid in tids_all:
            bz = per_target_eval[tid]["arms"]["M0_OFF"][field]
            vy = per_target_eval[tid]["arms"][arm_y][field]
            bk = "base_0" if bz == 0 else ("base_1" if bz == 1 else "base_missing")
            bands[bk]["n"] += 1
            bands[bk]["tids"].append(tid)
            if vy == 0:
                bands[bk]["y_0"] += 1
            elif vy == 1:
                bands[bk]["y_1"] += 1
            else:
                bands[bk]["y_missing"] += 1
        return bands

    def _three_way(row_prefix: str, field: str) -> Dict[str, Any]:
        items_ce = [
            {"w": pdb_to_w_ce[per_target_eval[tid]["pdb_id"]], "b": per_target_eval[tid]["arms"][f"{row_prefix}_OFF"][field], "s": per_target_eval[tid]["arms"][f"{row_prefix}_Seq2D"][field], "c": per_target_eval[tid]["arms"][f"{row_prefix}_Shuffled2D"][field]}
            for tid in tids_all
        ]
        return compute_three_way_common_support(items_ce)

    METRICS_SPEC = (
        ("pr_dockq_equal", True), ("pr_fnat_equal", True), ("rna_tm_c3p_lnat", True), ("rna_tm_c1p_lnat", True),
        ("rna_c1p_rmsd_A", False), ("rna_c4p_rmsd_A", False), ("rna_lddt_c1p", True), ("rna_native_bp_f1", True),
        ("prot_ca_rmsd_A", False), ("prot_lddt_ca", True), ("clashes_lt15", False), ("breaks_all_ccd_gt22", False),
        ("geom_feasible_01", True),
    )

    def _extract_sample_metrics(s_obj: Dict[str, Any]) -> Dict[str, Optional[float]]:
        f = s_obj["fold"]
        return {
            "pr_dockq_equal": safe_fp64_or_none(s_obj.get("pr_dockq_equal")) if s_obj.get("complete_pr_interfaces") else None,
            "pr_fnat_equal": safe_fp64_or_none(s_obj.get("pr_fnat_equal")) if s_obj.get("complete_pr_interfaces") else None,
            "rna_tm_c3p_lnat": safe_fp64_or_none(f.get("rna_tm_c3p_lnat")),
            "rna_tm_c1p_lnat": safe_fp64_or_none(f.get("rna_tm_c1p_lnat")),
            "rna_c1p_rmsd_A": safe_fp64_or_none(f.get("rna_c1p_rmsd_A")),
            "rna_c4p_rmsd_A": safe_fp64_or_none(f.get("rna_c4p_rmsd_A")),
            "rna_lddt_c1p": safe_fp64_or_none(f.get("rna_lddt_c1p")),
            "rna_native_bp_f1": safe_fp64_or_none(f["rna_native_3d_bp"].get("f1")),
            "prot_ca_rmsd_A": safe_fp64_or_none(f.get("prot_ca_rmsd_A")),
            "prot_lddt_ca": safe_fp64_or_none(f.get("prot_lddt_ca")),
            "clashes_lt15": safe_fp64_or_none(s_obj.get("clashes_lt15")),
            "breaks_all_ccd_gt22": safe_fp64_or_none(s_obj.get("breaks_all_ccd_gt22")),
            "geom_feasible_01": 1.0 if s_obj.get("geom_feasible") is True else (0.0 if s_obj.get("geom_feasible") is False else None),
        }

    def _summarize_paired_units(unit_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
        per_m: Dict[str, Dict[str, Any]] = {}
        delta_units: List[Dict[str, Any]] = []
        per_iface_fnat_deltas: List[float] = []
        per_iface_fnat_unit_ids: List[str] = []

        for uid, oz, oy in unit_pairs:
            mz, my = _extract_sample_metrics(oz), _extract_sample_metrics(oy)
            du: Dict[str, Any] = {"unit_id": uid}
            for m, _ in METRICS_SPEC:
                vz, vy = mz[m], my[m]
                du[m] = (vy - vz) if (vz is not None and vy is not None) else None
            delta_units.append(du)
            if oz.get("complete_pr_interfaces") and oy.get("complete_pr_interfaces"):
                iz_map = oz.get("pr_interfaces", {})
                iy_map = oy.get("pr_interfaces", {})
                for ik in sorted(set(iz_map.keys()) & set(iy_map.keys())):
                    fz = safe_fp64_or_none(iz_map[ik].get("fnat"))
                    fy = safe_fp64_or_none(iy_map[ik].get("fnat"))
                    if fz is not None and fy is not None:
                        per_iface_fnat_deltas.append(fy - fz)
                        per_iface_fnat_unit_ids.append(f"{uid}|{ik}")

        for m, higher_better in METRICS_SPEC:
            valid_ids = [du["unit_id"] for du in delta_units if du[m] is not None]
            ds = [float(du[m]) for du in delta_units if du[m] is not None]
            zs = [float(_extract_sample_metrics(oz)[m]) for uid, oz, oy in unit_pairs if _extract_sample_metrics(oz)[m] is not None and _extract_sample_metrics(oy)[m] is not None]
            ys = [float(_extract_sample_metrics(oy)[m]) for uid, oz, oy in unit_pairs if _extract_sample_metrics(oz)[m] is not None and _extract_sample_metrics(oy)[m] is not None]
            per_m[m] = {
                "higher_is_better": higher_better,
                "n_common_units": len(ds),
                "mean_z": float(np.mean(zs)) if ds else None,
                "mean_y": float(np.mean(ys)) if ds else None,
                "mean_paired_delta": float(np.mean(ds)) if ds else None,
                "median_paired_delta": float(np.median(ds)) if ds else None,
                "min_paired_delta": float(np.min(ds)) if ds else None,
                "max_paired_delta": float(np.max(ds)) if ds else None,
                "n_improved_gt_1e6": sum(1 for d in ds if (d if higher_better else -d) > 1e-6),
                "n_worsened_lt_m1e6": sum(1 for d in ds if (d if higher_better else -d) < -1e-6),
                "valid_unit_ids": valid_ids,
            }

        firewalls = {
            "rna_tm_c3p_vs_pr_dockq": compute_metric_pair_firewall(delta_units, metric_a="rna_tm_c3p_lnat", metric_b="pr_dockq_equal", a_higher_is_better=True, b_higher_is_better=True),
            "rna_c1p_rmsd_vs_pr_dockq": compute_metric_pair_firewall(delta_units, metric_a="rna_c1p_rmsd_A", metric_b="pr_dockq_equal", a_higher_is_better=False, b_higher_is_better=True),
            "rna_c4p_rmsd_vs_pr_dockq": compute_metric_pair_firewall(delta_units, metric_a="rna_c4p_rmsd_A", metric_b="pr_dockq_equal", a_higher_is_better=False, b_higher_is_better=True),
            "rna_native_bp_f1_vs_pr_dockq": compute_metric_pair_firewall(delta_units, metric_a="rna_native_bp_f1", metric_b="pr_dockq_equal", a_higher_is_better=True, b_higher_is_better=True),
            "geom_feasible_vs_pr_dockq": compute_metric_pair_firewall(delta_units, metric_a="geom_feasible_01", metric_b="pr_dockq_equal", a_higher_is_better=True, b_higher_is_better=True),
        }
        return {
            "n_total_paired_units": len(unit_pairs),
            "per_interface_fnat_paired_summary": {
                "n_common_interface_pairs": len(per_iface_fnat_deltas),
                "mean_delta_fnat": float(np.mean(per_iface_fnat_deltas)) if per_iface_fnat_deltas else None,
                "valid_unit_interface_ids": per_iface_fnat_unit_ids,
            },
            "metrics": per_m,
            "fold_vs_interface_and_geometry_firewalls": firewalls,
        }

    def _slot_matched_contrast(arm_z: str, arm_y: str, use_tids: List[str]) -> Dict[str, Any]:
        pairs = []
        for tid in use_tids:
            for sk in ("u", "v"):
                sz = per_target_eval[tid]["arms"][arm_z]["sets"][sk]["samples"]
                sy = per_target_eval[tid]["arms"][arm_y]["sets"][sk]["samples"]
                for i in range(5):
                    pairs.append((f"{tid}:{sk}:s{i}", sz[i], sy[i]))
        return _summarize_paired_units(pairs)

    def _blind_top1_contrast(arm_z: str, arm_y: str, use_tids: List[str], *, mode_idx_key: str) -> Dict[str, Any]:
        pairs = []
        for tid in use_tids:
            for sk in ("u", "v"):
                sz_set = per_target_eval[tid]["arms"][arm_z]["sets"][sk]
                sy_set = per_target_eval[tid]["arms"][arm_y]["sets"][sk]
                iz, iy = sz_set.get(mode_idx_key), sy_set.get(mode_idx_key)
                if iz is not None and iy is not None:
                    pairs.append((f"{tid}:{sk}", sz_set["samples"][iz], sy_set["samples"][iy]))
        return {"selection_index_key": mode_idx_key, "n_total_sets": len(use_tids) * 2, **_summarize_paired_units(pairs)}

    delivery_cov = {}
    for ak in EXECUTED_ARMS:
        delivery_cov[ak] = {
            "targets_both_sets_feasible_of_12": sum(1 for tid in tids_all if per_target_eval[tid]["arms"][ak]["delivered_both_sets_feasible"]),
            "sets_feasible_of_24": sum(1 for tid in tids_all for sk in ("u", "v") if per_target_eval[tid]["arms"][ak]["sets"][sk]["feasible_top1_idx"] is not None),
            "slots_feasible_of_120": sum(1 for tid in tids_all for sk in ("u", "v") for so in per_target_eval[tid]["arms"][ak]["sets"][sk]["samples"] if so["geom_feasible"]),
            "slots_complete_pr_interfaces_of_120": sum(1 for tid in tids_all for sk in ("u", "v") for so in per_target_eval[tid]["arms"][ak]["sets"][sk]["samples"] if so["complete_pr_interfaces"]),
            "targets_primary_binary_Y_pass_of_12": sum(1 for tid in tids_all if per_target_eval[tid]["arms"][ak]["target_binary_primary_Y"] == 1),
            "targets_raw_unconstrained_top1_pass_of_12": sum(1 for tid in tids_all if per_target_eval[tid]["arms"][ak]["target_binary_raw_unconstrained_aux"] == 1),
        }

    return {
        **meta_block,
        "derived_coverage_strata_from_nhmmer_dedup_lt10": {
            "low_coverage_dedup_lt10_tids": low_cov_tids,
            "high_coverage_dedup_ge10_tids": high_cov_tids,
            "dedup_nonquery_valid_rows_by_tid": cohort["dedup_rows_by_tid"],
        },
        "delivery_coverage_per_arm": delivery_cov,
        "primary_binary_endpoint_contrasts_delivery_inclusive": {
            "joint_primary_family": {
                "M0_Seq2D_vs_M0_OFF": _build_contrast("M0_OFF", "M0_Seq2D", "target_binary_primary_Y"),
                "M1_Seq2D_vs_M1_OFF": _build_contrast("M1_OFF", "M1_Seq2D", "target_binary_primary_Y"),
            },
            "secondary_descriptive": {
                "joint_M1_Seq2D_vs_M0_OFF": _build_contrast("M0_OFF", "M1_Seq2D", "target_binary_primary_Y"),
                "rna_msa_main_M1_OFF_vs_M0_OFF": _build_contrast("M0_OFF", "M1_OFF", "target_binary_primary_Y"),
                "rna_msa_under_2d_M1_Seq2D_vs_M0_Seq2D": _build_contrast("M0_Seq2D", "M1_Seq2D", "target_binary_primary_Y"),
                "interaction_S1_B1_minus_S0_B0": _build_interaction("target_binary_primary_Y"),
                "low_coverage_stratum_dedup_lt10": _build_contrast("M0_OFF", "M1_Seq2D", "target_binary_primary_Y", low_cov_tids),
                "high_coverage_stratum_dedup_ge10": _build_contrast("M0_OFF", "M1_Seq2D", "target_binary_primary_Y", high_cov_tids),
                "base_band_conditional_transitions": {ak: _base_band(ak, "target_binary_primary_Y") for ak in ("M0_Seq2D", "M1_OFF", "M1_Seq2D")},
            },
            "three_way_specificity_control": {
                "M0_row": _three_way("M0", "target_binary_primary_Y"),
                "M1_row": _three_way("M1", "target_binary_primary_Y"),
            },
        },
        "auxiliary_binary_contrasts_raw_unconstrained_top1_no_geom_gate": {
            "joint_primary_family": {
                "M0_Seq2D_vs_M0_OFF": _build_contrast("M0_OFF", "M0_Seq2D", "target_binary_raw_unconstrained_aux"),
                "M1_Seq2D_vs_M1_OFF": _build_contrast("M1_OFF", "M1_Seq2D", "target_binary_raw_unconstrained_aux"),
            },
            "secondary_descriptive": {
                "joint_M1_Seq2D_vs_M0_OFF": _build_contrast("M0_OFF", "M1_Seq2D", "target_binary_raw_unconstrained_aux"),
                "rna_msa_main_M1_OFF_vs_M0_OFF": _build_contrast("M0_OFF", "M1_OFF", "target_binary_raw_unconstrained_aux"),
                "rna_msa_under_2d_M1_Seq2D_vs_M0_Seq2D": _build_contrast("M0_Seq2D", "M1_Seq2D", "target_binary_raw_unconstrained_aux"),
                "interaction_S1_B1_minus_S0_B0": _build_interaction("target_binary_raw_unconstrained_aux"),
                "low_coverage_stratum_dedup_lt10": _build_contrast("M0_OFF", "M1_Seq2D", "target_binary_raw_unconstrained_aux", low_cov_tids),
                "high_coverage_stratum_dedup_ge10": _build_contrast("M0_OFF", "M1_Seq2D", "target_binary_raw_unconstrained_aux", high_cov_tids),
                "base_band_conditional_transitions": {ak: _base_band(ak, "target_binary_raw_unconstrained_aux") for ak in ("M0_Seq2D", "M1_OFF", "M1_Seq2D")},
            },
        },
        "blind_selected_top1_continuous_contrasts_separated_from_slot_matched": {
            "score_of_geometry_filtered_top1_full_N12": {
                "M0_Seq2D_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M0_Seq2D", tids_all, mode_idx_key="feasible_top1_idx"),
                "M1_Seq2D_vs_M1_OFF": _blind_top1_contrast("M1_OFF", "M1_Seq2D", tids_all, mode_idx_key="feasible_top1_idx"),
                "M1_OFF_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M1_OFF", tids_all, mode_idx_key="feasible_top1_idx"),
                "M1_Seq2D_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M1_Seq2D", tids_all, mode_idx_key="feasible_top1_idx"),
            },
            "raw_unconstrained_top1_aux_full_N12": {
                "M0_Seq2D_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M0_Seq2D", tids_all, mode_idx_key="raw_unconstrained_top1_idx"),
                "M1_Seq2D_vs_M1_OFF": _blind_top1_contrast("M1_OFF", "M1_Seq2D", tids_all, mode_idx_key="raw_unconstrained_top1_idx"),
                "M1_OFF_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M1_OFF", tids_all, mode_idx_key="raw_unconstrained_top1_idx"),
                "M1_Seq2D_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M1_Seq2D", tids_all, mode_idx_key="raw_unconstrained_top1_idx"),
            },
            "raw_unconstrained_top1_aux_high_cov_stratum": {
                "M0_Seq2D_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M0_Seq2D", high_cov_tids, mode_idx_key="raw_unconstrained_top1_idx"),
                "M1_Seq2D_vs_M1_OFF": _blind_top1_contrast("M1_OFF", "M1_Seq2D", high_cov_tids, mode_idx_key="raw_unconstrained_top1_idx"),
                "M1_OFF_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M1_OFF", high_cov_tids, mode_idx_key="raw_unconstrained_top1_idx"),
                "M1_Seq2D_vs_M0_OFF": _blind_top1_contrast("M0_OFF", "M1_Seq2D", high_cov_tids, mode_idx_key="raw_unconstrained_top1_idx"),
            },
        },
        "slot_matched_paired_continuous_contrasts": {
            "full_cohort_N12": {
                "M0_Seq2D_vs_M0_OFF": _slot_matched_contrast("M0_OFF", "M0_Seq2D", tids_all),
                "M1_Seq2D_vs_M1_OFF": _slot_matched_contrast("M1_OFF", "M1_Seq2D", tids_all),
                "M1_OFF_vs_M0_OFF": _slot_matched_contrast("M0_OFF", "M1_OFF", tids_all),
                "M1_Seq2D_vs_M0_OFF": _slot_matched_contrast("M0_OFF", "M1_Seq2D", tids_all),
            },
            "high_coverage_stratum_dedup_ge10": {
                "M0_Seq2D_vs_M0_OFF": _slot_matched_contrast("M0_OFF", "M0_Seq2D", high_cov_tids),
                "M1_Seq2D_vs_M1_OFF": _slot_matched_contrast("M1_OFF", "M1_Seq2D", high_cov_tids),
                "M1_OFF_vs_M0_OFF": _slot_matched_contrast("M0_OFF", "M1_OFF", high_cov_tids),
                "M1_Seq2D_vs_M0_OFF": _slot_matched_contrast("M0_OFF", "M1_Seq2D", high_cov_tids),
            },
        },
        "per_target_evaluation": per_target_eval,
    }


# =============================================================================
# PART 5: SYNTHETIC UNIT TEST CLOSING EVERY §246.3 & §246.4 COUNTEREXAMPLE!
# =============================================================================
def run_synthetic_unit_test(scratch_parent: Path) -> Dict[str, Any]:
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise RuntimeError(f"ERR_SYNTH_UNIT_TEST_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_SYNTH_UNIT_TEST_REQUIRES_EMPTY_CUDA_VISIBLE_DEVICES")

    class _Blocked(socket.socket):
        def __init__(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_EVAL_V2_UNIT_TEST")
    socket.socket = _Blocked  # type: ignore[assignment]
    urllib.request.urlopen = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_HARD_BLOCKED"))  # type: ignore[assignment]

    # 1. Exercise REAL production frozen metadata loader (§246.3 #1) — zero references touched!
    cohort = load_frozen_cohort_metadata()
    assert cohort["G_components"] == 3 and cohort["comp_sizes"] == {"C01": 8, "C02": 2, "C03": 2}
    assert cohort["high_cov_tids_dedup_ge10"] == ["T09", "T10"] and len(cohort["low_cov_tids_dedup_lt10"]) == 10

    # 2. Exact rational Codex #2 §120 boundary + Kleene 36 + empty/G=1/LOCO + interaction
    c120_ce = [
        {"cluster": "C1", "w": Fraction(1, 2), "z": 0, "y": 1},
        {"cluster": "C2", "w": Fraction(1, 8), "z": 1, "y": 0},
        {"cluster": "C2", "w": Fraction(1, 8), "z": 1, "y": None},
        {"cluster": "C2", "w": Fraction(1, 8), "z": 1, "y": None},
        {"cluster": "C2", "w": Fraction(1, 8), "z": 1, "y": None},
    ]
    r_ce = compute_exact_binary_contrast(c120_ce)
    r_te = compute_exact_binary_contrast([{**r, "w": Fraction(1, 5)} for r in c120_ce])
    assert r_ce["D"]["exact"] == "5/8" and r_ce["A"]["exact"] == "3/8" and r_ce["A_over_D"]["exact"] == "3/5"
    assert [x["exact"] for x in r_ce["missingness_admissible_range"]] == ["0", "3/8"]
    assert r_te["D"]["exact"] == "2/5" and r_te["A"]["exact"] == "0" and [x["exact"] for x in r_te["missingness_admissible_range"]] == ["-3/5", "0"]

    # 3. Full-FP64 threshold boundary (§246.3 #2): NO early rounding!
    sel_ok = {"errata_v12_pre_eval_status": "SELECTED_PENDING_REF_EVAL"}
    st_below1, v_below1 = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=0.2299996, complete_pr_interfaces=True)
    st_next, v_next = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=math.nextafter(0.23, 0.0), complete_pr_interfaces=True)
    st_exact, v_exact = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=0.23, complete_pr_interfaces=True)
    st_incomp, v_incomp = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=0.999999, complete_pr_interfaces=False)
    st_nan, v_nan = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=float("nan"), complete_pr_interfaces=True)
    assert (st_below1, v_below1) == ("DELIVERED_FAIL_SCORE", 0)
    assert (st_next, v_next) == ("DELIVERED_FAIL_SCORE", 0)
    assert (st_exact, v_exact) == ("DELIVERED_PASS", 1)
    assert (st_incomp, v_incomp) == ("UNEXECUTED_OR_EVAL_FAILED", None)
    assert (st_nan, v_nan) == ("UNEXECUTED_OR_EVAL_FAILED", None)

    # 4. Canonical RNA position preservation with unresolved internal gap (§246.4)!
    # Canonical sequence: A(0) C(1) G(2-UNRESOLVED) U(3) U(4); native has (0, 4) AU pair -> MUST survive gap!
    tmp = Path(tempfile.mkdtemp(prefix=".ev3c_v2_st_", dir=str(scratch_parent)))
    try:
        def _make_2iface_cif(dst: Path, *, include_chain_c: bool = True, shift_c: float = 0.0) -> None:
            st = gemmi.Structure(); st.name = "SYN2"; m = gemmi.Model("1")
            # Chain A: protein at z=0
            ch_a = gemmi.Chain("A")
            for i in range(6):
                r = gemmi.Residue(); r.name = "ALA"; r.seqid = gemmi.SeqId(i + 1, " "); r.subchain = "A"; r.label_seq = i + 1; r.entity_type = gemmi.EntityType.Polymer
                for an, dx, dy, dz in (("N", 0.0, 0.0, 0.0), ("CA", 1.4, 0.0, 0.0), ("C", 2.4, 1.0, 0.0), ("O", 2.4, 2.2, 0.0), ("CB", 1.4, -1.0, 1.0)):
                    a = gemmi.Atom(); a.name = an; a.element = gemmi.Element(an[0]); a.pos = gemmi.Position(dx + i * 3.8, dy, dz); a.occ = 1.0; a.b_iso = 20.0; r.add_atom(a)
                ch_a.add_residue(r)
            m.add_chain(ch_a)
            # Chain B: RNA at z=4.0 (contacts BOTH Chain A at z=0 AND Chain C at z=8.0!)
            ch_b = gemmi.Chain("B")
            for i in range(6):
                r = gemmi.Residue(); r.name = "A" if i % 2 == 0 else "U"; r.seqid = gemmi.SeqId(i + 1, " "); r.subchain = "B"; r.label_seq = i + 1; r.entity_type = gemmi.EntityType.Polymer
                for an, dx, dy, dz in (("P", 0.0, 0.0, 4.0), ("O5'", 1.2, 0.0, 4.0), ("C5'", 2.2, 0.5, 4.0), ("C4'", 3.0, 1.2, 4.0), ("C3'", 3.5, 0.0, 4.0), ("O3'", 4.5, -0.5, 4.0), ("C1'", 2.5, 2.2, 4.0)):
                    a = gemmi.Atom(); a.name = an; a.element = gemmi.Element(an[0]); a.pos = gemmi.Position(dx + i * 3.8, dy, dz); a.occ = 1.0; a.b_iso = 20.0; r.add_atom(a)
                ch_b.add_residue(r)
            m.add_chain(ch_b)
            # Chain C: second distinct protein (VAL) at z=8.0 (+ optional shift_c perturbation!)
            if include_chain_c:
                ch_c = gemmi.Chain("C")
                for i in range(6):
                    r = gemmi.Residue(); r.name = "VAL"; r.seqid = gemmi.SeqId(i + 1, " "); r.subchain = "C"; r.label_seq = i + 1; r.entity_type = gemmi.EntityType.Polymer
                    for an, dx, dy, dz in (("N", 0.0, 0.0, 8.0), ("CA", 1.4, 0.0, 8.0), ("C", 2.4, 1.0, 8.0), ("O", 2.4, 2.2, 8.0), ("CB", 1.4, -1.0, 7.2)):
                        a = gemmi.Atom(); a.name = an; a.element = gemmi.Element(an[0]); a.pos = gemmi.Position(dx + i * 3.8 + shift_c, dy + shift_c * 0.5, dz + shift_c * 0.5); a.occ = 1.0; a.b_iso = 20.0; r.add_atom(a)
                    ch_c.add_residue(r)
                m.add_chain(ch_c)
            st.add_model(m); st.setup_entities(); st.assign_serial_numbers()
            st.make_mmcif_document().write_file(str(dst))

        c_nat = tmp / "nat2.cif"
        c_self = tmp / "pred2_self.cif"
        c_pert = tmp / "pred2_pert.cif"
        c_drop = tmp / "pred2_dropC.cif"
        _make_2iface_cif(c_nat, include_chain_c=True, shift_c=0.0)
        _make_2iface_cif(c_self, include_chain_c=True, shift_c=0.0)
        _make_2iface_cif(c_pert, include_chain_c=True, shift_c=4.0)
        _make_2iface_cif(c_drop, include_chain_c=False, shift_c=0.0)

        dq_out = run_dockq_full_iface_batch(c_nat, [
            {"tag": "self", "path": str(c_self)},
            {"tag": "pert", "path": str(c_pert)},
            {"tag": "dropC", "path": str(c_drop)},
        ])
        assert dq_out["expected_native_pr_interfaces"] == ["AB", "BC"]
        r_self = dq_out["results"]["self"]
        r_pert = dq_out["results"]["pert"]
        r_drop = dq_out["results"]["dropC"]
        assert r_self["complete_pr_interfaces"] is True and abs(r_self["pr_dockq_equal"] - 1.0) < 1e-12
        assert r_pert["complete_pr_interfaces"] is True
        dq_ab = r_pert["pr_interfaces"]["A:B"]["DockQ"]
        dq_bc = r_pert["pr_interfaces"]["B:C"]["DockQ"]
        assert abs(dq_ab - 1.0) < 1e-12 and dq_bc < 0.95 and abs(r_pert["pr_dockq_equal"] - 0.5 * (dq_ab + dq_bc)) < 1e-15
        # Missing interface MUST fail closed to UNKNOWN (`complete_pr_interfaces=False, pr_dockq_equal=None`)!
        assert r_drop["complete_pr_interfaces"] is False and r_drop["pr_dockq_equal"] is None
        drop_st, drop_bin = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=r_drop["pr_dockq_equal"], complete_pr_interfaces=r_drop["complete_pr_interfaces"])
        assert (drop_st, drop_bin) == ("UNEXECUTED_OR_EVAL_FAILED", None)

        # §248.2 #2: Stubbed native self-comparison with AB=1.0, BC=NaN MUST NOT shrink expected_ifaces to ["AB"]!
        dq_nan_stub = run_dockq_full_iface_batch(c_nat, [{"tag": "self", "path": str(c_self)}], _test_stub_self_nan_iface="BC")
        assert dq_nan_stub["native_self_check_ok"] is False and dq_nan_stub["expected_native_pr_interfaces"] == ["AB", "BC"]
        r_stub = dq_nan_stub["results"]["self"]
        assert r_stub["complete_pr_interfaces"] is False and r_stub["reason"] == "NATIVE_SELF_INTERFACE_ANOMALY" and r_stub["pr_dockq_equal"] is None
        stub_st, stub_bin = resolve_per_set_errata_v12_status(sel_ok, pr_dockq_of_selected_top1=r_stub["pr_dockq_equal"], complete_pr_interfaces=r_stub["complete_pr_interfaces"])
        assert (stub_st, stub_bin) == ("UNEXECUTED_OR_EVAL_FAILED", None)

        # §248.2 #1: Real revision gate tests on 3 synthetic mmCIF headers (match, minor drift 1.1->1.2, missing history)!
        cif_ok = tmp / "rev_ok.cif"
        cif_drift = tmp / "rev_drift.cif"
        cif_miss = tmp / "rev_miss.cif"
        cif_ok.write_text("data_9TST\n_entry.id 9TST\nloop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.revision_date\n_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n1 2025-12-17 1 0\n2 2026-01-28 1 1\n", encoding="utf-8")
        cif_drift.write_text("data_9TST\n_entry.id 9TST\nloop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.revision_date\n_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n1 2025-12-17 1 0\n2 2026-02-05 1 2\n", encoding="utf-8")
        cif_miss.write_text("data_9TST\n_entry.id 9TST\n", encoding="utf-8")
        exp_rb = ["REL", "2025-12-17T00:00:00Z", "2026-01-28T00:00:00Z", 1, 1]
        _, rm_ok = parse_cif_mod_parent_and_revisions_strict(cif_ok)
        rev_ver_ok = verify_cif_revision_binding_strict(rm_ok, expected_pdb_id="9TST", expected_revision_binding=exp_rb)
        assert rev_ver_ok["revision_binding_verified"] is True
        rev_drift_caught = False
        try:
            _, rm_dr = parse_cif_mod_parent_and_revisions_strict(cif_drift)
            verify_cif_revision_binding_strict(rm_dr, expected_pdb_id="9TST", expected_revision_binding=exp_rb)
        except RuntimeError as e:
            rev_drift_caught = ("ERR_REVISION_BINDING_MISMATCH" in str(e))
        rev_miss_caught = False
        try:
            _, rm_ms = parse_cif_mod_parent_and_revisions_strict(cif_miss)
            verify_cif_revision_binding_strict(rm_ms, expected_pdb_id="9TST", expected_revision_binding=exp_rb)
        except RuntimeError as e:
            rev_miss_caught = ("ERR_MISSING_REVISION_HISTORY" in str(e))
        assert rev_drift_caught and rev_miss_caught

        # §253: RCSB BioAssembly `-assembly1.cif.gz` placeholder `_entry.id == XXXX` semantic binding matrix!
        cif_ent_full = tmp / "ent_full.cif"
        cif_ent_full.write_text(
            "data_9TST\n_entry.id 9TST\n"
            "_struct.title 'Crystal structure of test RNP complex'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "'polypeptide(L)' ACDEFG\npolyribonucleotide ACGUU\n"
            "loop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.revision_date\n"
            "_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n"
            "1 2025-12-17 1 0\n2 2026-01-28 1 1\n",
            encoding="utf-8",
        )
        cif_asm_xxxx_ok = tmp / "asm_xxxx_ok.cif"
        cif_asm_xxxx_ok.write_text(
            "data_XXXX\n_entry.id XXXX\n"
            "_struct.title\n;Crystal structure of\ntest   RNP complex\n;\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "polyribonucleotide\n;ACG\nUU\n;\n'polypeptide(L)' ACDEFG\n",
            encoding="utf-8",
        )
        cif_asm_xxxx_bad_title = tmp / "asm_xxxx_bad_title.cif"
        cif_asm_xxxx_bad_title.write_text(
            "data_XXXX\n_entry.id XXXX\n"
            "_struct.title 'DIFFERENT structure title'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "'polypeptide(L)' ACDEFG\npolyribonucleotide ACGUU\n",
            encoding="utf-8",
        )
        cif_asm_xxxx_bad_seq = tmp / "asm_xxxx_bad_seq.cif"
        cif_asm_xxxx_bad_seq.write_text(
            "data_XXXX\n_entry.id XXXX\n"
            "_struct.title 'Crystal structure of test RNP complex'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "'polypeptide(L)' ACDEFG\npolyribonucleotide ACGUA\n",
            encoding="utf-8",
        )
        cif_asm_wrong_id = tmp / "asm_wrong_id.cif"
        cif_asm_wrong_id.write_text(
            "data_9ZZZ\n_entry.id 9ZZZ\n"
            "_struct.title 'Crystal structure of test RNP complex'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "'polypeptide(L)' ACDEFG\npolyribonucleotide ACGUU\n",
            encoding="utf-8",
        )
        _, rm_ef = parse_cif_mod_parent_and_revisions_strict(cif_ent_full)
        _, rm_ax_ok = parse_cif_mod_parent_and_revisions_strict(cif_asm_xxxx_ok)
        rv_xxxx = verify_cif_revision_binding_strict(rm_ef, expected_pdb_id="9TST", expected_revision_binding=exp_rb, asm1_rev_meta=rm_ax_ok)
        assert rv_xxxx["verification_basis"] == "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_XXXX_TITLE_AND_ENTITY_POLY_EXACT_MATCH"
        assert rv_xxxx["asm1_entry_id_raw"] == "XXXX" and rv_xxxx["asm1_title_exact_match"] is True and rv_xxxx["asm1_entity_poly_exact_match"] is True

        def _expect_err(p_asm: Path, substr: str) -> bool:
            _, rm_a = parse_cif_mod_parent_and_revisions_strict(p_asm)
            try:
                verify_cif_revision_binding_strict(rm_ef, expected_pdb_id="9TST", expected_revision_binding=exp_rb, asm1_rev_meta=rm_a)
                return False
            except RuntimeError as exc:
                return substr in str(exc)

        asm_xxxx_bad_title_rejected = _expect_err(cif_asm_xxxx_bad_title, "ERR_ASM1_XXXX_TITLE_MISMATCH")
        asm_xxxx_bad_seq_rejected = _expect_err(cif_asm_xxxx_bad_seq, "ERR_ASM1_XXXX_ENTITY_POLY_MISMATCH")
        asm_wrong_id_rejected = _expect_err(cif_asm_wrong_id, "ERR_ASM1_ENTRY_ID_MISMATCH_OBS_9ZZZ_EXP_9TST")
        assert asm_xxxx_bad_title_rejected and asm_xxxx_bad_seq_rejected and asm_wrong_id_rejected

        # §248.2 #3: Exact Codex #1 ACGUU duplicate-U counterexample (missing pos 3 vs missing pos 4 vs ambiguous)!
        u_pair_atoms = {"C1'": np.array([10.5, 0.0, 0.0]), "C3'": np.array([10.5, 0.0, 0.0]), "C4'": np.array([10.5, 0.0, 0.0]), "O4": np.array([5.9, 1.0, 0.0]), "N3": np.array([5.9, -1.0, 0.0])}
        pred_ch_acguu = {
            "B": {
                "type": "RNA", "seq": "ACGUU",
                "residues": [
                    {"code1": "A", "atoms": {"C1'": np.array([0.0, 0.0, 0.0]), "C3'": np.array([0.0, 0.0, 0.0]), "C4'": np.array([0.0, 0.0, 0.0]), "N6": np.array([3.0, 1.0, 0.0]), "N1": np.array([3.0, -1.0, 0.0])}},
                    {"code1": "C", "atoms": {"C1'": np.array([0.0, 0.0, 3.4]), "C3'": np.array([0.0, 0.0, 3.4]), "C4'": np.array([0.0, 0.0, 3.4])}},
                    {"code1": "G", "atoms": {"C1'": np.array([0.0, 0.0, 6.8]), "C3'": np.array([0.0, 0.0, 6.8]), "C4'": np.array([0.0, 0.0, 6.8])}},
                    {"code1": "U", "atoms": dict(u_pair_atoms)},
                    {"code1": "U", "atoms": dict(u_pair_atoms)},
                ],
            }
        }
        # Case A: missing pos 3 -> orig_label_seqs = [1, 2, 3, 5] -> 0-based [0, 1, 2, 4] -> (0, 4) AU pair valid!
        st_m3, pos_m3 = resolve_exact_canonical_positions_from_label_seq("ACGU", [1, 2, 3, 5], "ACGUU")
        nat_m3 = {"B": {"type": "RNA", "seq": "ACGU", "residues": [pred_ch_acguu["B"]["residues"][i] for i in (0, 1, 2, 4)]}}
        fold_m3 = compute_fold_metrics_given_directed_chain_map(pred_ch_acguu, nat_m3, {"B": "B"}, nat_canon_pos_by_chain={"B": pos_m3})
        assert st_m3 == "EXACT_FROM_LABEL_SEQ_ID" and fold_m3["rna_native_3d_bp"]["nat_bp_count"] == 1 and fold_m3["rna_native_3d_bp"]["f1"] == 1.0
        # Case B: missing pos 4 -> orig_label_seqs = [1, 2, 3, 4] -> 0-based [0, 1, 2, 3] -> (0, 3) sep=3 < 4 -> 0 native BP!
        st_m4, pos_m4 = resolve_exact_canonical_positions_from_label_seq("ACGU", [1, 2, 3, 4], "ACGUU")
        nat_m4 = {"B": {"type": "RNA", "seq": "ACGU", "residues": [pred_ch_acguu["B"]["residues"][i] for i in (0, 1, 2, 3)]}}
        fold_m4 = compute_fold_metrics_given_directed_chain_map(pred_ch_acguu, nat_m4, {"B": "B"}, nat_canon_pos_by_chain={"B": pos_m4})
        assert st_m4 == "EXACT_FROM_LABEL_SEQ_ID" and fold_m4["rna_native_3d_bp"]["nat_bp_count"] == 0 and fold_m4["rna_native_3d_bp"]["status"] == "UNDEFINED_ZERO_NATIVE_BP"
        # Case C: missing label_seq -> AMBIGUOUS_UNRECOVERABLE -> UNKNOWN_AMBIGUOUS_CANONICAL_POS!
        st_amb, pos_amb = resolve_exact_canonical_positions_from_label_seq("ACGU", [1, 2, None, 5], "ACGUU")
        fold_amb = compute_fold_metrics_given_directed_chain_map(pred_ch_acguu, nat_m3, {"B": "B"}, nat_canon_pos_by_chain={"B": pos_amb})
        assert st_amb == "AMBIGUOUS_UNRECOVERABLE" and fold_amb["rna_native_3d_bp"]["status"] == "UNKNOWN_AMBIGUOUS_CANONICAL_POS" and fold_amb["rna_native_3d_bp"]["f1"] is None

        # Test restricted `torch.load(..., weights_only=True)` on synthetic `.pt` dict
        pt_t = tmp / "t_wonly.pt"
        torch.save({"opaque_target_id": "T01", "n_atoms": 2, "arms": {"M0_OFF": {"u": torch.zeros((5, 2, 3), dtype=torch.float32)}}}, pt_t)
        pt_re = torch.load(pt_t, weights_only=True, map_location="cpu")
        assert pt_re["opaque_target_id"] == "T01" and pt_re["arms"]["M0_OFF"]["u"].shape == (5, 2, 3)

        # 5. Exercise FULL production `assemble_prelocked_statistical_report` on synthetic 12-target cohort!
        synth_per_t: Dict[str, Any] = {}
        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            pdb = cohort["tid_to_recon"][tid]["pdb_id"]
            arms_d: Dict[str, Any] = {}
            for ak in EXECUTED_ARMS:
                is_hi = tid in cohort["high_cov_tids_dedup_ge10"]
                # Make T09/T10 show synthetic gain on M1_Seq2D vs M0_OFF, keep others 0
                y_val = 1 if (is_hi and ak == "M1_Seq2D") else 0
                dq_v = 0.55 if y_val == 1 else 0.15
                tm_v = 0.72 if y_val == 1 else 0.45
                samps = [{
                    "sample_idx": s, "complete_pr_interfaces": True, "pr_dockq_equal": dq_v, "pr_fnat_equal": dq_v,
                    "pr_interfaces": {"A:B": {"DockQ": dq_v, "fnat": dq_v}},
                    "geom_feasible": True, "clashes_lt15": 0, "breaks_all_ccd_gt22": 0,
                    "fold": {"rna_tm_c3p_lnat": tm_v, "rna_tm_c1p_lnat": tm_v, "rna_c1p_rmsd_A": 3.0, "rna_c4p_rmsd_A": 3.1, "rna_lddt_c1p": 0.7, "prot_ca_rmsd_A": 1.2, "prot_lddt_ca": 0.9, "rna_native_3d_bp": {"status": "COMPUTED", "f1": 0.8}},
                } for s in range(5)]
                arms_d[ak] = {
                    "execution_status": "EXECUTED", "target_binary_primary_Y": y_val, "target_binary_raw_unconstrained_aux": y_val,
                    "delivered_both_sets_feasible": True,
                    "sets": {
                        "u": {"feasible_top1_idx": 0, "raw_unconstrained_top1_idx": 0, "samples": samps},
                        "v": {"feasible_top1_idx": 0, "raw_unconstrained_top1_idx": 0, "samples": samps},
                    },
                }
            for ak in UNAVAIL_ARMS:
                arms_d[ak] = {"execution_status": "NOT_EXECUTED_CONTROL_UNAVAILABLE", "target_binary_primary_Y": None, "target_binary_raw_unconstrained_aux": None}
            synth_per_t[tid] = {"opaque_target_id": tid, "pdb_id": pdb, "arms": arms_d}

        synth_rep = assemble_prelocked_statistical_report(cohort, synth_per_t, meta_block={"schema": "synth_e2e_check"})
        # On high_cov subgroup (T09, T10 = C02): original cluster weight = 1/3, conditional mean = 1!
        hi_sub = synth_rep["primary_binary_endpoint_contrasts_delivery_inclusive"]["secondary_descriptive"]["high_coverage_stratum_dedup_ge10"]
        assert hi_sub["original_cohort_contribution"]["cluster_equal"]["A"]["exact"] == "1/3"
        assert hi_sub["conditional_within_subgroup_renormalized"]["cluster_equal"]["A"]["exact"] == "1"
        assert synth_rep["primary_binary_endpoint_contrasts_delivery_inclusive"]["three_way_specificity_control"]["M0_row"]["status"] == "UNDEFINED_EMPTY_COMMON_SUPPORT"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "schema": "phase5_card5_gate3c_eval_synthetic_unit_test_v3",
        "real_frozen_cohort_metadata_loaded_and_verified": {
            "G_components": cohort["G_components"],
            "comp_sizes": cohort["comp_sizes"],
            "high_cov_tids_dedup_ge10": cohort["high_cov_tids_dedup_ge10"],
            "n_low_cov_tids_dedup_lt10": len(cohort["low_cov_tids_dedup_lt10"]),
        },
        "codex2_sec120_boundary_exact": {
            "cluster_equal": {"D": r_ce["D"]["exact"], "A": r_ce["A"]["exact"], "A_over_D": r_ce["A_over_D"]["exact"], "range": [x["exact"] for x in r_ce["missingness_admissible_range"]]},
            "target_equal": {"D": r_te["D"]["exact"], "A": r_te["A"]["exact"], "range": [x["exact"] for x in r_te["missingness_admissible_range"]]},
        },
        "unrounded_fp64_threshold_guards": {
            "0_2299996_fail": [st_below1, v_below1],
            "nextafter_0_23_fail": [st_next, v_next],
            "exact_0_23_pass": [st_exact, v_exact],
            "incomplete_iface_unknown": [st_incomp, v_incomp],
            "nan_unknown": [st_nan, v_nan],
        },
        "revision_gate_tests_v4": {
            "exact_match_pass": rev_ver_ok["revision_binding_verified"],
            "minor_drift_rejected": rev_drift_caught,
            "missing_history_rejected": rev_miss_caught,
            "asm1_xxxx_title_and_entity_poly_match_pass": rv_xxxx["verification_basis"],
            "asm1_xxxx_bad_title_rejected": asm_xxxx_bad_title_rejected,
            "asm1_xxxx_bad_entity_poly_rejected": asm_xxxx_bad_seq_rejected,
            "asm1_wrong_non_xxxx_id_rejected": asm_wrong_id_rejected,
        },
        "companion_dockq_v2_two_iface_and_self_nan_tests": {
            "expected_ifaces": dq_out["expected_native_pr_interfaces"],
            "self_complete_dq": r_self["pr_dockq_equal"],
            "perturbed_unequal_ab_bc_mean": [dq_ab, dq_bc, r_pert["pr_dockq_equal"]],
            "dropped_chain_complete_flag_and_status": [r_drop["complete_pr_interfaces"], r_drop["pr_dockq_equal"], drop_st, drop_bin],
            "stub_self_nan_expected_unshrunk_and_unknown": [dq_nan_stub["native_self_check_ok"], dq_nan_stub["expected_native_pr_interfaces"], r_stub["complete_pr_interfaces"], r_stub["reason"], stub_st, stub_bin],
        },
        "acguu_duplicate_u_label_seq_bp_tests_v3": {
            "omit_pos3_bp1_f1": [fold_m3["rna_native_3d_bp"]["nat_bp_count"], fold_m3["rna_native_3d_bp"]["f1"]],
            "omit_pos4_bp0_status": [fold_m4["rna_native_3d_bp"]["nat_bp_count"], fold_m4["rna_native_3d_bp"]["status"]],
            "ambiguous_label_seq_status": [fold_amb["rna_native_3d_bp"]["status"], fold_amb["rna_native_3d_bp"]["f1"]],
        },
        "weights_only_true_pt_load_pass": True,
        "production_aggregation_e2e_subgroup_contrib_vs_cond": {
            "high_cov_orig_cluster_contrib_A": hi_sub["original_cohort_contribution"]["cluster_equal"]["A"]["exact"],
            "high_cov_cond_cluster_A": hi_sub["conditional_within_subgroup_renormalized"]["cluster_equal"]["A"]["exact"],
        },
        "ALL_EVAL_V4_SYNTHETIC_UNIT_TESTS_PASS": True,
    }


# =============================================================================
# PART 6: ROOT-ONLY LOCKED SINGLE EVALUATION (STRICT PRE-UNSEAL INTEGRITY!)
# =============================================================================
def fetch_via_clash_proxy(url: str, dst: Path) -> Dict[str, Any]:
    handler = urllib.request.ProxyHandler({"http": CLASH_HTTP_PROXY, "https": CLASH_HTTP_PROXY})
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers={"User-Agent": "RFMcoFold-Card5-Gate3C-Eval-v2/1.0"})
    t0 = time.perf_counter()
    with opener.open(req, timeout=60) as resp:
        status = int(resp.status)
        body = resp.read()
    assert status == 200 and len(body) > 100, f"Bad fetch {url}: status={status} len={len(body)}"
    dst.write_bytes(body)
    return {"url": url, "status": status, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "elapsed_s": round(time.perf_counter() - t0, 4)}


def _assert_mode(p: Path, exp_octal: int) -> None:
    obs = stat.S_IMODE(p.stat().st_mode)
    if obs != exp_octal:
        raise RuntimeError(f"ERR_FROZEN_MODE_MISMATCH_{p.name}_OBS_{oct(obs)}_EXP_{oct(exp_octal)}")


def verify_all_pre_unseal_frozen_anchors(blind_dir: Path, blind_audit_json: Path, cohort: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Verifies EVERY frozen script, auditor, worker, ledger, directory mode, master lock, and all 12 per-target
    COMMIT/JSON/.pt hashes BEFORE a single network request is ever sent (§246.4!)."""
    for fp, exp_sha in (
        (PINNED_G3_V3_PY, PINNED_G3_V3_SHA),
        (PINNED_AUD_V2_PY, PINNED_AUD_V2_SHA),
        (PINNED_DOCKQ_WORKER, PINNED_DOCKQ_WORKER_SHA),
    ):
        _assert_mode(fp, 0o444)
        assert sha256_file(fp) == exp_sha, f"Frozen tool SHA mismatch: {fp}"

    _assert_mode(blind_dir, 0o555)
    _assert_mode(blind_audit_json, 0o444)
    aud = json_loads_strict(blind_audit_json.read_text(encoding="utf-8"))
    assert aud.get("ALL_GATE3B_BLIND_LOCK_AUDITS_V2_PASS") is True
    assert aud.get("counted_executed_slots") == 480 and aud.get("counted_unavailable_slots") == 240

    master_p = blind_dir / "gate3_c5_1_blind_lock_v3_nobody.json"
    _assert_mode(master_p, 0o444)
    assert sha256_file(master_p) == aud["master_blind_lock_sha256"]
    master = json_loads_strict(master_p.read_text(encoding="utf-8"))

    for tid in cohort["tids_sorted"]:
        tdir = blind_dir / tid
        _assert_mode(tdir, 0o555)
        cm_p = tdir / f"COMMIT_{tid}.json"
        js_p = tdir / f"blind_lock_{tid}.json"
        pt_p = tdir / f"blind_coords_{tid}.pt"
        for f_p in (cm_p, js_p, pt_p):
            _assert_mode(f_p, 0o444)
        cm = json_loads_strict(cm_p.read_text(encoding="utf-8"))
        assert cm["commit_verified"] is True and cm["opaque_target_id"] == tid
        assert sha256_file(js_p) == cm["json_sha256"]
        assert sha256_file(pt_p) == cm["pt_sha256"]
        assert master["targets"][tid]["commit_marker_sha256"] == sha256_file(cm_p)
        assert master["targets"][tid]["blind_coords_sha256"] == cm["pt_sha256"]

    return aud, master


def run_fetch_and_eval_locked_once(
    blind_dir: Path,
    blind_audit_json: Path,
    refs_dir: Path,
    out_dir: Path,
    global_exec_ledger_path: Path,
    batch_id: str,
) -> Dict[str, Any]:
    if os.getuid() != 0:
        raise RuntimeError("ERR_LOCKED_REFERENCE_EVAL_MUST_RUN_AS_ROOT")
    if refs_dir.exists():
        raise RuntimeError(f"ERR_REFS_DIR_MUST_NOT_EXIST_NO_CACHE_REUSE_{refs_dir}")
    if global_exec_ledger_path.exists():
        raise RuntimeError(f"ERR_GLOBAL_SINGLE_EXEC_LEDGER_ALREADY_EXISTS_{global_exec_ledger_path}")

    cohort = load_frozen_cohort_metadata()
    aud, master = verify_all_pre_unseal_frozen_anchors(blind_dir, blind_audit_json, cohort)

    # Atomic fixed-path global single-execution lock BEFORE any fetch (§248.3!)
    refs_dir.mkdir(mode=0o700, exist_ok=False)
    os.chown(refs_dir, 0, 0)
    os.chmod(refs_dir, 0o700)
    fetch_started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    this_script_sha = sha256_file(Path(__file__).resolve())
    audit_json_sha = sha256_file(blind_audit_json)

    exec_state: Dict[str, Any] = {
        "schema": "phase5_card5_gate3c_global_single_exec_ledger_v4",
        "batch_id": batch_id,
        "state": "IN_PROGRESS",
        "bound_anchors": {
            "eval_script_sha256": this_script_sha,
            "gate3_engine_v3_sha256": PINNED_G3_V3_SHA,
            "blind_auditor_v2_sha256": PINNED_AUD_V2_SHA,
            "dockq_worker_v2_sha256": PINNED_DOCKQ_WORKER_SHA,
            "blind_audit_json_sha256": audit_json_sha,
            "master_blind_lock_sha256": aud["master_blind_lock_sha256"],
            "blind_dir": str(blind_dir),
            "refs_dir": str(refs_dir),
            "out_dir": str(out_dir),
        },
        "fetch_started_utc": fetch_started_utc,
        "first_ref_downloaded_utc": None,
        "first_score_visible_utc": None,
        "eval_finished_utc": None,
        "completed_tids": [],
    }
    fd_g = os.open(str(global_exec_ledger_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd_g, (json.dumps(exec_state, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        os.fsync(fd_g)
    finally:
        os.close(fd_g)

    def _flush_exec_state() -> None:
        global_exec_ledger_path.write_text(json.dumps(exec_state, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    t_all0 = time.perf_counter()
    fetch_ledger: Dict[str, Any] = {}
    per_target_eval: Dict[str, Any] = {}

    tmp_work = Path(tempfile.mkdtemp(prefix=".g3c_v4_work_", dir=str(refs_dir)))
    try:
        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            rrow = cohort["tid_to_recon"][tid]
            pdb_id = str(rrow["pdb_id"])
            cl_id = cohort["pdb_to_cluster"][pdb_id]
            w_ce = cohort["pdb_to_w_ce"][pdb_id]
            print(f"\n[Gate3C v4 {idx:02d}/12] {tid} -> {pdb_id} ({cl_id}, w_ce={w_ce})", flush=True)

            # 1. Fetch BOTH authoritative entry `<PDB>.cif.gz` (for revision gate!) & BA1 `<PDB>-assembly1.cif.gz` via Clash!
            entry_gz = refs_dir / f"{pdb_id}.cif.gz"
            f_entry = fetch_via_clash_proxy(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", entry_gz)
            if exec_state["first_ref_downloaded_utc"] is None:
                exec_state["first_ref_downloaded_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                _flush_exec_state()
            os.chmod(entry_gz, 0o400)

            asm1_gz = refs_dir / f"{pdb_id}-assembly1.cif.gz"
            f_asm1 = fetch_via_clash_proxy(f"https://files.rcsb.org/download/{pdb_id}-assembly1.cif.gz", asm1_gz)
            os.chmod(asm1_gz, 0o400)

            entry_parent_map, entry_rev_meta = parse_cif_mod_parent_and_revisions_strict(entry_gz)
            clean_nat_cif = refs_dir / f"{pdb_id}_ba1_clean.cif"
            nat_meta = write_clean_native_ba1_cif(asm1_gz, clean_nat_cif, extra_parent_map=entry_parent_map)
            os.chmod(clean_nat_cif, 0o400)

            # Mandatory revision & entry-ID gate BEFORE scoring (§248.2 #1)!
            rev_check = verify_cif_revision_binding_strict(
                entry_rev_meta,
                expected_pdb_id=pdb_id,
                expected_revision_binding=rrow["revision_binding"],
                asm1_rev_meta=nat_meta["cif_revision_meta"],
            )
            nat_meta["revision_binding_verification"] = rev_check

            nat_chains = extract_polymer_chains_from_cif(clean_nat_cif)
            bij_check = verify_bijective_ba1_chain_assignment(nat_chains, cohort["mv_by_tid"][tid]["entities"])
            nat_meta["bijective_ba1_chain_check"] = bij_check

            # Build exact canonical 0-based residue positions from preserved original `label_seq` (§248.2 #3)!
            nat_canon_pos_by_chain: Dict[str, Optional[List[int]]] = {}
            canon_pos_status_by_chain: Dict[str, str] = {}
            cm_by_cid = {c["clean_chain"]: c for c in nat_meta["chains"]}
            for cid, assign in bij_check["assignments"].items():
                c_st, c_pos = resolve_exact_canonical_positions_from_label_seq(
                    cm_by_cid[cid]["resolved_seq"], cm_by_cid[cid]["orig_label_seqs"], assign["canonical_seq"]
                )
                nat_canon_pos_by_chain[cid] = c_pos
                canon_pos_status_by_chain[cid] = c_st
            nat_meta["canonical_pos_status_by_chain"] = canon_pos_status_by_chain

            fetch_ledger[tid] = {
                "pdb_id": pdb_id, "cluster_id": cl_id,
                "expected_revision_binding_from_gate1": rrow["revision_binding"],
                "entry_cif_fetch": f_entry, "asm1_fetch": f_asm1,
                "clean_nat_cif_sha256": sha256_file(clean_nat_cif),
                "nat_ba1_meta": nat_meta,
            }

            pt_p = blind_dir / tid / f"blind_coords_{tid}.pt"
            pt = torch.load(pt_p, weights_only=True, map_location="cpu")
            t_lock = master["targets"][tid]

            t_tmp = tmp_work / tid
            t_tmp.mkdir(parents=True, exist_ok=True)
            pred_items: List[Dict[str, str]] = []
            tag_to_cif: Dict[str, Path] = {}
            for ak in EXECUTED_ARMS:
                for sk in ("u", "v"):
                    coords = pt["arms"][ak][sk].numpy()
                    for s_i in range(5):
                        tag = f"{ak}__{sk}__s{s_i}"
                        c_p = t_tmp / f"{tag}.cif"
                        write_pred_cif_from_pt(coords[s_i], pt, c_p)
                        pred_items.append({"tag": tag, "path": str(c_p)})
                        tag_to_cif[tag] = c_p

            dq_resp = run_dockq_full_iface_batch(clean_nat_cif, pred_items)
            if exec_state["first_score_visible_utc"] is None:
                exec_state["first_score_visible_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                _flush_exec_state()
            dq_batch = dq_resp["results"]

            arms_eval: Dict[str, Any] = {}
            for ak in EXECUTED_ARMS:
                arm_sets_eval: Dict[str, Any] = {}
                set_bin_prim: Dict[str, Optional[int]] = {}
                set_bin_raw: Dict[str, Optional[int]] = {}
                for sk in ("u", "v"):
                    js_s = t_lock["arms"][ak]["sets"][sk]
                    sel = js_s["blind_selection"]
                    samples_eval = []
                    for s_i in range(5):
                        tag = f"{ak}__{sk}__s{s_i}"
                        dq = dq_batch[tag]
                        pred_ch = extract_polymer_chains_from_cif(tag_to_cif[tag])
                        n2p_map = dq.get("native_to_pred_chain_map", {})
                        fold = compute_fold_metrics_given_directed_chain_map(
                            pred_ch, nat_chains, n2p_map, nat_canon_pos_by_chain=nat_canon_pos_by_chain
                        ) if n2p_map else {
                            "prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None,
                            "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None,
                            "rna_native_3d_bp": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                        }
                        samples_eval.append({
                            "sample_idx": s_i,
                            "ranking_score": js_s["confidence"][s_i].get("ranking_score"),
                            "geom_feasible": bool(js_s["geometry"][s_i]["feasible"]),
                            "clashes_lt15": js_s["geometry"][s_i]["clashes_lt15"],
                            "breaks_all_ccd_gt22": js_s["geometry"][s_i]["breaks_all_ccd_gt22"],
                            "complete_pr_interfaces": bool(dq["complete_pr_interfaces"]),
                            "dockq_reason": dq["reason"],
                            "n_expected_pr_ifaces": int(dq["n_expected_pr_ifaces"]),
                            "n_observed_pr_ifaces": int(dq["n_observed_pr_ifaces"]),
                            "pr_dockq_equal": safe_fp64_or_none(dq.get("pr_dockq_equal")),
                            "pr_fnat_equal": safe_fp64_or_none(dq.get("pr_fnat_equal")),
                            "pr_prec_equal": safe_fp64_or_none(dq.get("pr_prec_equal")),
                            "pr_irmsd_equal": safe_fp64_or_none(dq.get("pr_irmsd_equal")),
                            "pr_lrmsd_equal": safe_fp64_or_none(dq.get("pr_lrmsd_equal")),
                            "pr_interfaces": dq.get("pr_interfaces", {}),
                            "pp_interfaces": dq.get("pp_interfaces", {}),
                            "mapping_direction": dq.get("mapping_direction", "native_to_pred"),
                            "native_to_pred_chain_map": n2p_map,
                            "fold": fold,
                        })

                    f_idx = sel.get("feasible_top1_idx")
                    r_idx = sel.get("raw_unconstrained_top1_idx")
                    f_dq = samples_eval[f_idx]["pr_dockq_equal"] if f_idx is not None else None
                    f_comp = samples_eval[f_idx]["complete_pr_interfaces"] if f_idx is not None else False
                    r_dq = samples_eval[r_idx]["pr_dockq_equal"] if r_idx is not None else None
                    r_comp = samples_eval[r_idx]["complete_pr_interfaces"] if r_idx is not None else False

                    errata_st, s_bin = resolve_per_set_errata_v12_status(
                        sel, pr_dockq_of_selected_top1=f_dq, complete_pr_interfaces=f_comp, executed=True
                    )
                    set_bin_prim[sk] = s_bin
                    set_bin_raw[sk] = (None if ((not r_comp) or r_dq is None) else (1 if r_dq >= DOCKQ_PASS_THRESHOLD else 0))

                    arm_sets_eval[sk] = {
                        "errata_v12_final_status": errata_st,
                        "set_binary_primary": s_bin,
                        "feasible_top1_idx": f_idx,
                        "score_of_geometry_filtered_top1_pr_dockq": f_dq,
                        "score_of_geometry_filtered_top1_complete_ifaces": f_comp,
                        "raw_unconstrained_top1_idx": r_idx,
                        "raw_unconstrained_top1_pr_dockq": r_dq,
                        "raw_unconstrained_top1_complete_ifaces": r_comp,
                        "raw_unconstrained_top1_pass_023": set_bin_raw[sk],
                        "samples": samples_eval,
                    }

                y_prim = kleene_and3(set_bin_prim["u"], set_bin_prim["v"])
                y_raw = kleene_and3(set_bin_raw["u"], set_bin_raw["v"])
                arms_eval[ak] = {
                    "execution_status": "EXECUTED",
                    "target_binary_primary_Y": y_prim,
                    "target_binary_raw_unconstrained_aux": y_raw,
                    "delivered_both_sets_feasible": (arm_sets_eval["u"]["feasible_top1_idx"] is not None and arm_sets_eval["v"]["feasible_top1_idx"] is not None),
                    "sets": arm_sets_eval,
                }
                u_r = arm_sets_eval["u"]["raw_unconstrained_top1_pr_dockq"]
                v_r = arm_sets_eval["v"]["raw_unconstrained_top1_pr_dockq"]
                print(
                    f"  {ak:8s} | Y_prim={y_prim} ({arm_sets_eval['u']['errata_v12_final_status']}/{arm_sets_eval['v']['errata_v12_final_status']}) "
                    f"| rawTop1_DQ=({None if u_r is None else round(u_r,4)}, {None if v_r is None else round(v_r,4)}) | Y_raw={y_raw}",
                    flush=True,
                )

            for ak in UNAVAIL_ARMS:
                arms_eval[ak] = {
                    "execution_status": "NOT_EXECUTED_CONTROL_UNAVAILABLE",
                    "target_binary_primary_Y": None,
                    "target_binary_raw_unconstrained_aux": None,
                    "sets": {"u": {"errata_v12_final_status": "UNEXECUTED_OR_EVAL_FAILED", "set_binary_primary": None}, "v": {"errata_v12_final_status": "UNEXECUTED_OR_EVAL_FAILED", "set_binary_primary": None}},
                }

            per_target_eval[tid] = {
                "opaque_target_id": tid,
                "pdb_id": pdb_id,
                "cluster_id": cl_id,
                "weight_cluster_equal": frac_rec(w_ce),
                "weight_target_equal": frac_rec(Fraction(1, 12)),
                "native_self_check_ok": dq_resp["native_self_check_ok"],
                "native_self_anomalies": dq_resp["native_self_anomalies"],
                "expected_native_pr_interfaces": dq_resp["expected_native_pr_interfaces"],
                "expected_native_pr_meta": dq_resp["expected_native_pr_meta"],
                "m1_search_status": cohort["rna_by_tid"][tid]["nhmmer_accounting"]["search_status"],
                "seq2d_availability_status": cohort["rna_by_tid"][tid]["expected_2d_bundle"]["seq2d_arm_status"],
                "arms": arms_eval,
            }
            exec_state["completed_tids"].append(tid)
            _flush_exec_state()
            shutil.rmtree(t_tmp, ignore_errors=True)

        eval_finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta_block = {
            "schema": "phase5_card5_gate3c_c5_1_locked_reference_evaluation_v4",
            "batch_id": batch_id,
            "evaluation_state": "LOCKED_EVALUATION_COMPLETED_ONCE",
            "timestamps_utc": {
                "fetch_started_utc": fetch_started_utc,
                "first_ref_downloaded_utc": exec_state["first_ref_downloaded_utc"],
                "first_score_visible_utc": exec_state["first_score_visible_utc"],
                "eval_finished_utc": eval_finished_utc,
            },
            "total_eval_wall_s": round(time.perf_counter() - t_all0, 3),
            "localrel_included": False,
            "permanent_cohort_disclosures": {
                "track1_strict_clean": "N=0 (NO_ESTIMAND)",
                "track2_strict_unknown_no_obs_spr_null_assumption": "N=0 (NO_ESTIMAND)",
                "track2_conditional_frozen_receipt": "N=12, G=3 (C01=8, C02=2, C03=2), max_cluster_share=66.67%, discrete_sign_p_min=0.25",
                "active_intervention_support": "ONLY C02 (T09=9XZQ, T10=9XZS), n_active=2, G_active=1 (ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE), original_cluster_weight=1/3, target_weight=1/6",
                "shuffled2d_common_support_D_sub": "0/12 (S-C and C-B UNDEFINED_EMPTY_COMMON_SUPPORT)",
                "dockq_binary_threshold": DOCKQ_PASS_THRESHOLD,
            },
            "verified_frozen_anchors": {
                "eval_script_v4_sha256": this_script_sha,
                "gate3_engine_v3_sha256": PINNED_G3_V3_SHA,
                "blind_auditor_v2_sha256": PINNED_AUD_V2_SHA,
                "dockq_companion_worker_v2_sha256": PINNED_DOCKQ_WORKER_SHA,
                "master_blind_lock_sha256": aud["master_blind_lock_sha256"],
                "blind_audit_json_sha256": audit_json_sha,
                "reconciliation_ledger_sha256": PINNED_RECON_SHA,
                "cluster_weights_sha256": PINNED_CLUSTER_SHA,
                "global_exec_ledger_path": str(global_exec_ledger_path),
            },
            "reference_fetch_ledger": fetch_ledger,
        }
        report = assemble_prelocked_statistical_report(cohort, per_target_eval, meta_block=meta_block)
        out_p = out_dir / "gate3c_c5_1_locked_reference_evaluation_v4_root.json"
        out_sha = write_json_strict_atomic(out_p, report)
        exec_state["state"] = "COMPLETED_ONCE"
        exec_state["eval_finished_utc"] = eval_finished_utc
        exec_state["report_sha256"] = out_sha
        _flush_exec_state()
        print(f"\nGATE3C_LOCKED_REFERENCE_EVAL_V4_DONE sha={out_sha} wall={report['total_eval_wall_s']}s", flush=True)
        return report
    except Exception as exc:
        exec_state["state"] = "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"
        exec_state["error"] = repr(exc)
        exec_state["halted_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _flush_exec_state()
        raise
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synthetic_unit_test", "fetch_and_eval_locked_once"), required=True)
    ap.add_argument("--blind_dir", default="")
    ap.add_argument("--blind_audit_json", default="")
    ap.add_argument("--refs_dir", default="")
    ap.add_argument("--global_exec_ledger_path", default=str(CARD5_DIR / "gate3c_c5_1_global_single_exec_ledger_v4.json"))
    ap.add_argument("--batch_id", default="PHASE5_CARD5_C5_1_LOCKED_ONCE_V4_20261230")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    if args.mode == "synthetic_unit_test":
        rep = run_synthetic_unit_test(out_dir)
        out_p = out_dir / "gate3c_eval_synthetic_unit_test_v4_nobody.json"
        sha = write_json_strict_atomic(out_p, rep)
        print(f"GATE3C_EVAL_SYNTH_UNIT_TEST_V4_OK sha256={sha}")
    else:
        assert args.blind_dir and args.blind_audit_json and args.refs_dir
        run_fetch_and_eval_locked_once(
            Path(args.blind_dir),
            Path(args.blind_audit_json),
            Path(args.refs_dir),
            out_dir,
            Path(args.global_exec_ledger_path),
            str(args.batch_id),
        )


if __name__ == "__main__":
    main()
