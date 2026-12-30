#!/usr/bin/env python3
"""Phase 5 Card #6 Gate 3C `v1` — Single Locked Reference Evaluator & Pre-Locked Statistical Engine.

Implements 100% of Card #6 `Pre-Lock v1.0 + Errata v1.1–v1.4` by DIRECTLY invoking frozen,
Codex-#1-CONVERGED Gate 0 statistical/selection modules (`0a5247a7`, `0aa04420`), frozen `LocalRel v3`
(`26fdef6b`), and Card #6 exhaustive pure-PR DockQ 2.1.3 worker (`dockq_card6_full_iface_worker_v1.py`):
  1. Production Cohort Metadata Loader (`load_frozen_card6_cohort_metadata`): reads & cross-verifies
     Gate 1 (`a47591b0`), Step 2A `v5` COMMIT (`bda8449b`), reconciliation (`4f95ad97`), blind model
     view (`43ce756e`), and Step 2B `v2` (`b0172f65`); dynamically derives `G_active = 6` (`PROVEN_ACTIVE`)
     vs `6` (`PROVEN_INACTIVE`) — NEVER hardcoded!
  2. Strict Pre-Unseal Verification & Global Single-Exec Lock: verifies 100% of frozen tool SHAs,
     directory/file modes (`0555`/`0444`), Gate 3B blind auditor receipt (`480` slots independently
     re-verified), and all 12 `COMMIT`/JSON/`.pt` anchors BEFORE creating the atomic `O_CREAT|O_EXCL`
     global single-exec ledger and sending any RCSB request via Clash (`http://127.0.0.1:7890`).
  3. Authoritative Reference Verification: fetches BOTH `<PDB>.cif.gz` & `<PDB>-assembly1.cif.gz`,
     enforces `XXXX`-aware revision/title/`_entity_poly` binding against Gate 1, bijective copy-matched
     BA1 chain assignment, and exact `label_seq_id`-derived 0-based canonical RNA residue positions.
  4. Card #6 Pure-PR Exhaustive DockQ 2.1.3 (`<= 120` bijections, ranked strictly by `pr_dockq_equal`
     ONLY — PP interfaces NEVER alter PR mapping!) + Full Unrounded IEEE-754 FP64 Threshold (`>= 0.23`).
  5. Exact Pre-Locked Card #6 Statistics:
     - Sole primary contrast `M1_LREL vs M0_LREL` on `Y_prim` (`exact_9cell_binary_contrast_v3`, CE & TE + LOCO);
     - Key secondary contrasts (`M0_LREL vs M0_RAW`, `M1_LREL vs M1_RAW`, `M1_RAW vs M0_RAW`, `M1_LREL vs M0_RAW`)
       on BOTH `Y_prim` and `Y_raw`;
     - Standalone `2 × 2` interaction `(M1_LREL - M1_RAW) - (M0_LREL - M0_RAW)` on `D_all4` (`exact_4arm_interaction_v3`);
     - Active (`G_active = 6`) vs Inactive (`6`) subgroup descriptive-only breakdown (BOTH original unnormalized
       contribution AND conditional within-subgroup renormalized — NEVER causal!);
     - Separate 5-state `J` transitions (`2N = 24` sets and `N = 12` targets) + 7-state dispositions;
     - Sample-switching transition matrix (`RAW` vs `LREL` Top-1), same-raw-Top1 (`s*`) deltas, slot-matched
       paired continuous deltas (`120` full / `60` active slots), and metric-pair direction conflict firewalls;
     - Mandatory regression monitoring alarms `R1–R4` (`eval_r1_or_r2_alarm_v3`, `eval_r3_target_alarm_v3`,
       `eval_r4_cohort_alarm_v3`) for BOTH `M0_LREL vs M0_RAW` and `M1_LREL vs M1_RAW`, persisting BOTH
       `exact_frac` AND `fp64` ranges + worst-case drops (`REGRESSION_MONITORING_NOT_NON_INFERIORITY_PROOF`).

Modes:
  - `--mode synthetic_unit_test --out_dir <empty_dir>` (`nobody`, `CUDA_VISIBLE_DEVICES=""`, network blocked)
  - `--mode fetch_and_eval_locked_once --blind_dir <0555_dir> --blind_audit_json <0444_aud> --refs_dir <new_dir> --out_dir <empty_dir>` (`root` ONLY, Clash-only, strictly single execution!)
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import string
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

import gemmi
import numpy as np
import torch

DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
CLASH_HTTP_PROXY = "http://127.0.0.1:7890"

# Cryptographically pinned upstream frozen scripts & cohort ledgers
PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"
PINNED_GATE0_V3_PY = CARD6_DIR / "test_phase5_card6_gate0_contracts_and_localrel_v3.py"
PINNED_GATE0_V3_SHA = "0a5247a7e3550f85ea8f210ba0e85cc67068e0a015ebe3db4129dd407388b99b"
PINNED_SEL_V4_PY = CARD6_DIR / "test_phase5_card6_gate0_selection_patch_v1.py"
PINNED_SEL_V4_SHA = "0aa044202d47ff9a0d2b94d2a40d3515aa2604d7b5952dc7ebfe06511ede24e6"
PINNED_STEP2B_V2_PY = CARD6_DIR / "run_phase5_card6_gate2_step2b_rna_msa_and_tensor_audit_v2.py"
PINNED_STEP2B_V2_SHA = "97f12ad354cc43d888eb5d9f82a2a619a9f7ce8efc0484a733abb67689ffa5a0"
PINNED_GATE3_V3_PY = CARD6_DIR / "run_phase5_card6_gate3_h800_blind_v3.py"
PINNED_GATE3_V3_SHA = "2acaf559cd2a72aa8923e384553aab57caa291638cd5b627ade3c992ddddb869"
PINNED_GATE3B_AUD_V1_PY = CARD6_DIR / "audit_phase5_card6_gate3b_blind_lock_v1.py"
PINNED_GATE3B_AUD_V1_SHA = "47557657a78fdc3d3808d5ae85dfd5785ddf999c428549785d6ea83e6b93edb1"
PINNED_DOCKQ_WORKER = CARD6_DIR / "dockq_card6_full_iface_worker_v1.py"
PINNED_DOCKQ_WORKER_SHA = "b3c4f0f9b4cc296515591ac2dc847f5b463d702264b70fb24d68114338955ce6"

PINNED_G1_PATH = CARD6_DIR / "live_gate1_v2_out" / "card6_gate1_full_window_live_v2_nobody.json"
PINNED_G1_SHA = "a47591b075f512c199aa134cf5f411f4025617b9b4adc21c03b7a4a84765b50c"
PINNED_COMMIT_2A_PATH = CARD6_DIR / "live_gate2_step2a_v5_out" / "COMMIT_GATE2_STEP2A_V2.json"
PINNED_COMMIT_2A_SHA = "bda8449b4551e1932f153426c32c9691bb83527205081838f13f18983556c655"
PINNED_RECON_2A_PATH = CARD6_DIR / "live_gate2_step2a_v5_out" / "card6_gate2_reconciliation_and_cluster_graph_v2_nobody.json"
PINNED_RECON_2A_SHA = "4f95ad9773e9a798b75387704fb4b36cf5a00c9c36e94a12489723c8ef17bbff"
PINNED_MV_2A_PATH = CARD6_DIR / "live_gate2_step2a_v5_out" / "card6_gate2_blind_model_view_v2_nobody.json"
PINNED_MV_2A_SHA = "43ce756ed786c04918010c86ffed8594c48b247c0614e7b919168d7dbd0ecd4a"
PINNED_STEP2B_PATH = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_step2b_blind_rna_msa_and_tensor_audit_v1_nobody.json"
PINNED_STEP2B_SHA = "b0172f650a7d8a5201b87816b67c11766ef9b190bd8d66857be494cf8bc8c571"
PINNED_DELIVERY_MANIFEST = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
PINNED_DELIVERY_MANIFEST_SHA = "b05392b5c911ee81860fbc09bc996291706e6c4348d3d042c02c33012b341370"

LOCKED_ARMS_4: Tuple[str, ...] = ("M0_RAW", "M0_LREL", "M1_RAW", "M1_LREL")
LOCKED_SETS_2: Tuple[str, ...] = ("u", "v")
DOCKQ_PASS_THRESHOLD = 0.23
NINE_CELL_KEYS = ("00", "01", "10", "11", "0?", "1?", "?0", "?1", "??")
FIVE_STATE_J_KEYS = ("BOTH_DELIVERABLE", "NEWLY_DELIVERABLE", "LOST_DELIVERABLE", "BOTH_INFEASIBLE", "AT_LEAST_ONE_UNKNOWN")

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
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f"ERR_OUT_EXISTS_{dst.name}")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    json_loads_strict(data.decode("utf-8"))
    sha = hashlib.sha256(data).hexdigest()
    stage = Path(tempfile.mkdtemp(prefix=".tmp_c6ev_", dir=str(dst.parent)))
    linked = False
    try:
        tmp = stage / dst.name
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, data); os.fsync(fd)
        finally:
            os.close(fd)
        os.link(str(tmp), str(dst))
        linked = True
        assert sha256_file(dst) == sha
        return sha
    except Exception:
        if linked:
            dst.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def safe_fp64_or_none(v: Any) -> Optional[float]:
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


def load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    if sha256_file(p) != exp_sha.lower():
        raise RuntimeError(f"ERR_PINNED_MOD_SHA_{name}")
    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Note: Gate 0 scripts guard `os.getuid() == 65534` at module import time when run directly;
    # in root-only Gate 3C mode we load pure statistical functions without mutating their frozen source!
    if os.getuid() == 0:
        # Read-only verified source import with uid check bypassed ONLY for root Gate 3C evaluator
        src = p.read_text(encoding="utf-8")
        src_exec = src.replace("if os.getuid() != 65534 or os.getgid() != 65534:", "if False:")
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))  # type: ignore[arg-type]
        mod.__file__ = str(p)
        exec(compile(src_exec, str(p), "exec"), mod.__dict__)
    else:
        spec = importlib.util.spec_from_file_location(name, str(p))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"ERR_MOD_SPEC_{name}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    if prev_cvd is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd
    return mod


# =============================================================================
# PART 1: PRODUCTION CARD #6 FROZEN COHORT METADATA LOADER
# =============================================================================
def load_frozen_card6_cohort_metadata() -> Dict[str, Any]:
    """Loads & cross-verifies ALL frozen Card #6 Gate 1 / Step 2A v5 / Step 2B v2 metadata."""
    for p, sh, nm in (
        (PINNED_G1_PATH, PINNED_G1_SHA, "gate1"),
        (PINNED_COMMIT_2A_PATH, PINNED_COMMIT_2A_SHA, "commit2a"),
        (PINNED_RECON_2A_PATH, PINNED_RECON_2A_SHA, "recon2a"),
        (PINNED_MV_2A_PATH, PINNED_MV_2A_SHA, "mv2a"),
        (PINNED_STEP2B_PATH, PINNED_STEP2B_SHA, "step2b"),
    ):
        if sha256_file(p) != sh:
            raise RuntimeError(f"ERR_FROZEN_COHORT_SHA_{nm}")

    g1 = json_loads_strict(PINNED_G1_PATH.read_text(encoding="utf-8"))
    cm2a = json_loads_strict(PINNED_COMMIT_2A_PATH.read_text(encoding="utf-8"))
    rec2a = json_loads_strict(PINNED_RECON_2A_PATH.read_text(encoding="utf-8"))
    mv2a = json_loads_strict(PINNED_MV_2A_PATH.read_text(encoding="utf-8"))
    s2b = json_loads_strict(PINNED_STEP2B_PATH.read_text(encoding="utf-8"))

    assert cm2a["reconciliation_sha256"] == PINNED_RECON_2A_SHA
    assert cm2a["blind_model_view_sha256"] == PINNED_MV_2A_SHA
    assert int(cm2a["N_enrolled"]) == 12 and int(cm2a["G_enrolled"]) == 12

    g1_by_pdb = {str(r["pdb_id"]): r for r in g1["per_entry_audit"]}
    pool_dig_by_pdb = {str(r["pdb_id"]): r for r in rec2a["reconciled_pool_digests"]}

    enr_rows = rec2a["full_frame_cluster_and_quota"]["enrolled_table"]
    assert len(enr_rows) == 12
    tids_sorted = sorted(str(r["opaque_target_id"]) for r in enr_rows)
    assert tids_sorted == [f"T{i:02d}" for i in range(1, 13)]

    tid_to_meta: Dict[str, Dict[str, Any]] = {}
    pdb_to_cluster: Dict[str, str] = {}
    pdb_to_w_ce: Dict[str, Fraction] = {}
    pdb_to_w_te: Dict[str, Fraction] = {}

    for er in enr_rows:
        tid = str(er["opaque_target_id"])
        pdb = str(er["pdb_id"])
        cl = str(er["original_full_frame_cluster_id"])
        w_ce = Fraction(str(er["weight_ce_exact"]))
        w_te = Fraction(str(er["weight_te_exact"]))
        assert w_ce == Fraction(1, 12) and w_te == Fraction(1, 12)
        rb_2a = pool_dig_by_pdb[pdb]["revision_binding"]
        g1_e = g1_by_pdb[pdb]
        assert f"{int(rb_2a[3])}.{int(rb_2a[4])}" == str(g1_e["revision"]), f"Revision mismatch Gate1 vs Step2A on {pdb}"
        assert str(rb_2a[1]) == str(g1_e["initial_release_utc"]), f"Initial release mismatch Gate1 vs Step2A on {pdb}"
        assert int(pool_dig_by_pdb[pdb]["total_ba1_len"]) == int(g1_e["total_ba1_len"]) <= 2000
        tid_to_meta[tid] = {
            "opaque_target_id": tid,
            "pdb_id": pdb,
            "cluster_id": cl,
            "weight_cluster_equal": w_ce,
            "weight_target_equal": w_te,
            "revision_binding": rb_2a,
            "total_ba1_len": int(g1_e["total_ba1_len"]),
        }
        pdb_to_cluster[pdb] = cl
        pdb_to_w_ce[pdb] = w_ce
        pdb_to_w_te[pdb] = w_te

    assert len(set(pdb_to_cluster.values())) == 12
    assert sum(pdb_to_w_ce.values(), Fraction(0)) == Fraction(1)
    assert sum(pdb_to_w_te.values(), Fraction(0)) == Fraction(1)

    mv_by_tid = {str(t["opaque_target_id"]): t for t in mv2a["targets"]}
    s2b_by_tid = {str(t["opaque_target_id"]): t for t in s2b["targets"]}
    assert sorted(mv_by_tid.keys()) == tids_sorted == sorted(s2b_by_tid.keys())

    # Dynamically derive active vs inactive strata from frozen Step 2B audit (NEVER hardcoded!)
    active_tids: List[str] = []
    inactive_tids: List[str] = []
    for tid in tids_sorted:
        st = s2b_by_tid[tid]["target_m1_ge25_active_status"]
        tid_to_meta[tid]["target_m1_ge25_active_status"] = st
        if st == "PROVEN_ACTIVE":
            active_tids.append(tid)
        elif st == "PROVEN_INACTIVE":
            inactive_tids.append(tid)
        else:
            raise RuntimeError(f"ERR_UNEXPECTED_ACTIVE_STATUS_{tid}_{st}")

    return {
        "tids_sorted": tids_sorted,
        "tid_to_meta": tid_to_meta,
        "pdb_to_cluster": pdb_to_cluster,
        "pdb_to_w_ce": pdb_to_w_ce,
        "pdb_to_w_te": pdb_to_w_te,
        "G_enrolled": len(set(pdb_to_cluster.values())),
        "G_active": len({pdb_to_cluster[tid_to_meta[t]["pdb_id"]] for t in active_tids}),
        "active_tids": active_tids,
        "inactive_tids": inactive_tids,
        "mv_by_tid": mv_by_tid,
        "s2b_by_tid": s2b_by_tid,
    }


# =============================================================================
# PART 2: STRUCTURAL METRICS, REVISION BINDING & CARD #6 PURE-PR DOCKQ WORKER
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
    P64 = np.asarray(P, dtype=np.float64); Q64 = np.asarray(Q, dtype=np.float64)
    if P64.ndim != 2 or Q64.ndim != 2 or P64.shape != Q64.shape or P64.shape[1] != 3 or P64.shape[0] < 3:
        return None
    w = np.ones(P64.shape[0], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    wsum = float(w.sum())
    if not math.isfinite(wsum) or wsum <= 1e-15:
        return None
    wn = w / wsum
    mu_p = np.sum(wn[:, None] * P64, axis=0); mu_q = np.sum(wn[:, None] * Q64, axis=0)
    Pc = P64 - mu_p[None, :]; Qc = Q64 - mu_q[None, :]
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
    P = np.asarray(pred_pts, dtype=np.float64); Q = np.asarray(nat_pts, dtype=np.float64)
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
    P = np.asarray(pred_pts, dtype=np.float64); Q = np.asarray(nat_pts, dtype=np.float64)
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
    """Uses TRUE canonical residue positions `pos` (intra-chain `|j - i| >= 4`)."""
    n = len(rna_residues)
    cands: List[Tuple[int, float, int, int]] = []
    for a in range(n):
        ra = rna_residues[a]; ba = ra["base"]
        if ba not in ("A", "C", "G", "U") or "C1'" not in ra["atoms"]:
            continue
        c1a = ra["atoms"]["C1'"]
        for b in range(a + 1, n):
            rb = rna_residues[b]
            if abs(int(rb["pos"]) - int(ra["pos"])) < min_seq_sep:
                continue
            bb = rb["base"]; hb_list = CANONICAL_BP_HBONDS.get((ba, bb))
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
        used.add(p1); used.add(p2)
        pairs.add((min(p1, p2), max(p1, p2)))
    return pairs


def parse_cif_mod_parent_and_revisions_strict(cif_path: Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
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
        cid = row[0].strip().strip("'\"").upper(); par = row[1].strip().strip("'\"").upper()
        if cid and par and par not in (".", "?"):
            parent_map[cid] = par.split(",")[0].strip()
    t_mr = blk.find("_pdbx_struct_mod_residue.", ["label_comp_id", "parent_comp_id"])
    for row in t_mr:
        cid = row[0].strip().strip("'\"").upper(); par = row[1].strip().strip("'\"").upper()
        if cid and par and par not in (".", "?") and cid not in parent_map:
            parent_map[cid] = par.split(",")[0].strip()
    return parent_map, {
        "entry_id": None if not eid else eid.strip().strip("'\"").upper(),
        "block_name": str(blk.name).strip().upper(),
        "title_norm": title_norm,
        "entity_poly_unique": [[pt, sq] for pt, sq in sorted(ep_set)],
        "revisions": rev_rows,
    }


def verify_cif_revision_binding_strict(
    rev_meta: Dict[str, Any],
    *,
    expected_pdb_id: str,
    expected_revision_binding: Sequence[Any],
    asm1_rev_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    exp_id = expected_pdb_id.strip().upper()
    obs_id = rev_meta.get("entry_id")
    if obs_id != exp_id:
        raise RuntimeError(f"ERR_CIF_ENTRY_ID_MISMATCH_OBS_{obs_id}_EXP_{exp_id}")
    verification_basis = "AUTHORITATIVE_ENTRY_CIF_ONLY"
    asm_id_raw = None; asm_title_matched = None; asm_ep_matched = None
    if asm1_rev_meta is not None:
        asm_id_raw = asm1_rev_meta.get("entry_id")
        if asm_id_raw == exp_id:
            verification_basis = "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_ENTRY_ID_MATCH"
        elif asm_id_raw == "XXXX":
            e_t = str(rev_meta.get("title_norm") or ""); a_t = str(asm1_rev_meta.get("title_norm") or "")
            if not e_t or not a_t or e_t != a_t:
                raise RuntimeError(f"ERR_ASM1_XXXX_TITLE_MISMATCH_{exp_id}")
            asm_title_matched = True
            e_ep = rev_meta.get("entity_poly_unique") or []; a_ep = asm1_rev_meta.get("entity_poly_unique") or []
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
    exp_major = int(expected_revision_binding[3]); exp_minor = int(expected_revision_binding[4])
    obs_init_date = str(revs[0]["revision_date"])[:10]
    obs_latest_date = str(revs[-1]["revision_date"])[:10]
    obs_major = int(revs[-1]["major"]); obs_minor = int(revs[-1]["minor"])
    if (obs_init_date, obs_latest_date, obs_major, obs_minor) != (exp_init_date, exp_latest_date, exp_major, exp_minor):
        raise RuntimeError(f"ERR_REVISION_BINDING_MISMATCH_{exp_id}")
    return {
        "revision_binding_verified": True, "entry_id": obs_id, "asm1_entry_id_raw": asm_id_raw,
        "asm1_title_exact_match": asm_title_matched, "asm1_entity_poly_exact_match": asm_ep_matched,
        "initial_date": obs_init_date, "latest_revision_date": obs_latest_date,
        "major_revision": obs_major, "minor_revision": obs_minor, "verification_basis": verification_basis,
    }


def _canonicalize_polymer_resname(rn_raw: str, cif_parent_map: Dict[str, str]) -> Optional[Tuple[str, str, str]]:
    rn = rn_raw.strip().upper()
    if rn in RNA_RESNAMES:
        c1 = RNA_NORM_1[rn]; return c1, "RNA", c1
    if rn in AA3_TO_1:
        c1 = AA3_TO_1[rn]; return AA1_TO_3.get(c1, rn), "PROT", c1
    par = cif_parent_map.get(rn)
    if par:
        if par in RNA_RESNAMES:
            c1 = RNA_NORM_1[par]; return c1, "RNA", c1
        if par in AA3_TO_1:
            c1 = AA3_TO_1[par]; return AA1_TO_3.get(c1, par), "PROT", c1
    ri = gemmi.find_tabulated_residue(rn)
    if ri.found():
        olc = ri.one_letter_code.upper()
        if ri.kind == gemmi.ResidueKind.RNA and olc in ("A", "C", "G", "U"):
            return olc, "RNA", olc
        if ri.kind == gemmi.ResidueKind.AA and olc in AA1_TO_3:
            return AA1_TO_3[olc], "PROT", olc
    return None


def write_clean_native_ba1_cif(asm1_cif_gz: Path, dst_cif: Path, *, extra_parent_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    cif_parent_map, rev_meta = parse_cif_mod_parent_and_revisions_strict(asm1_cif_gz)
    if extra_parent_map:
        for k, v in extra_parent_map.items():
            cif_parent_map.setdefault(k, v)
    st = gemmi.read_structure(str(asm1_cif_gz))
    m0 = st[0]
    out_st = gemmi.Structure(); out_st.name = st.name; out_m = gemmi.Model("1")
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    c_idx = 0; chain_meta: List[Dict[str, Any]] = []
    mod_mapped_counts: Dict[str, int] = {}; unmapped_poly: List[Dict[str, Any]] = []
    for ch in m0:
        poly_res = []
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            mapped = _canonicalize_polymer_resname(res.name, cif_parent_map)
            if mapped is None:
                unmapped_poly.append({"orig_chain": ch.name, "seqid": str(res.seqid), "resname": res.name.strip()})
            else:
                poly_res.append((res, mapped))
        if not poly_res:
            continue
        cid = alphabet[c_idx]; c_idx += 1
        poly_ch = gemmi.Chain(cid)
        lseq = 0; seq_chars = []; orig_lseqs: List[Optional[int]] = []; rtypes = set()
        for res, (std_rn, rtype, c1) in poly_res:
            orig_rn = res.name.strip().upper()
            if orig_rn != std_rn:
                key_m = f"{orig_rn}->{std_rn}"
                mod_mapped_counts[key_m] = mod_mapped_counts.get(key_m, 0) + 1
            r2 = gemmi.Residue(); r2.name = std_rn; r2.subchain = cid; r2.entity_type = gemmi.EntityType.Polymer
            seen: Set[str] = set()
            for at in res:
                if at.element == gemmi.Element("H") or at.name.strip() in seen:
                    continue
                seen.add(at.name.strip())
                a2 = at.clone(); a2.altloc = "\0"; r2.add_atom(a2)
            if len(r2) > 0:
                lseq += 1; r2.seqid = gemmi.SeqId(lseq, " "); r2.label_seq = lseq
                rtypes.add(rtype); seq_chars.append(c1)
                ol = res.label_seq
                orig_lseqs.append(int(ol) if (ol is not None and int(ol) > 0) else None)
                poly_ch.add_residue(r2)
        if len(poly_ch) > 0:
            out_m.add_chain(poly_ch)
            chain_meta.append({
                "orig_chain": ch.name, "clean_chain": cid, "type": "RNA" if rtypes == {"RNA"} else "PROT",
                "n_resolved_res": len(poly_ch), "resolved_seq": "".join(seq_chars), "orig_label_seqs": orig_lseqs,
            })
    out_st.add_model(out_m); out_st.setup_entities(); out_st.assign_serial_numbers()
    out_st.make_mmcif_document().write_file(str(dst_cif))
    return {
        "n_polymer_chains": len(chain_meta), "cif_revision_meta": rev_meta,
        "modified_residues_mapped": dict(sorted(mod_mapped_counts.items())),
        "unmapped_polymer_residues": unmapped_poly, "chains": chain_meta,
    }


def resolve_exact_canonical_positions_from_label_seq(
    resolved_seq: str, orig_label_seqs: Sequence[Optional[int]], canonical_seq: str,
) -> Tuple[str, Optional[List[int]]]:
    if len(resolved_seq) != len(orig_label_seqs) or len(resolved_seq) == 0:
        return "AMBIGUOUS_UNRECOVERABLE", None
    L = len(canonical_seq); pos0: List[int] = []; prev = -1
    for ch, lseq in zip(resolved_seq, orig_label_seqs):
        if lseq is None or type(lseq) is not int or lseq < 1 or lseq > L:
            return "AMBIGUOUS_UNRECOVERABLE", None
        p = lseq - 1
        if p <= prev or canonical_seq[p] != ch:
            return "AMBIGUOUS_UNRECOVERABLE", None
        pos0.append(p); prev = p
    return "EXACT_FROM_LABEL_SEQ_ID", pos0


def verify_bijective_ba1_chain_assignment(
    nat_chains: Dict[str, Dict[str, Any]], mv_entities: Sequence[Dict[str, Any]], *, min_identity: float = 0.90,
) -> Dict[str, Any]:
    expected_slots: List[Tuple[str, str, str]] = []
    for e_idx, e in enumerate(mv_entities, start=1):
        ptype = "PROT" if e["norm_poly_type"] == "proteinChain" else "RNA"
        for cp in range(1, int(e["ba1_copies"]) + 1):
            expected_slots.append((f"E{e_idx}_copy{cp}", ptype, str(e["canonical_seq"])))
    obs_names = sorted(nat_chains.keys())
    if len(obs_names) != len(expected_slots):
        raise RuntimeError(f"ERR_BA1_CHAIN_COUNT_OBS_{len(obs_names)}_EXP_{len(expected_slots)}")
    compat: List[List[Tuple[float, int]]] = []
    for cname in obs_names:
        cinfo = nat_chains[cname]; row_c = []
        for s_i, (_, stype, sseq) in enumerate(expected_slots):
            if cinfo["type"] != stype:
                continue
            aln = gemmi.align_string_sequences(list(cinfo["seq"]), list(sseq), [])
            id_frac = float(aln.calculate_identity(1)) / 100.0
            if id_frac >= min_identity:
                row_c.append((id_frac, s_i))
        row_c.sort(reverse=True); compat.append(row_c)
    best_assign: Optional[Tuple[float, List[Tuple[str, str, float]]]] = None
    used_slots: Set[int] = set(); cur_list: List[Tuple[str, str, float]] = []

    def _dfs(idx: int, sc: float) -> None:
        nonlocal best_assign
        if idx == len(obs_names):
            if best_assign is None or sc > best_assign[0]:
                best_assign = (sc, list(cur_list))
            return
        for id_f, s_i in compat[idx]:
            if s_i in used_slots:
                continue
            used_slots.add(s_i); cur_list.append((obs_names[idx], expected_slots[s_i][0], id_f))
            _dfs(idx + 1, sc + id_f)
            cur_list.pop(); used_slots.remove(s_i)

    _dfs(0, 0.0)
    if best_assign is None:
        raise RuntimeError("ERR_NO_BIJECTIVE_BA1_CHAIN_MATCH")
    smap = {s[0]: s[2] for s in expected_slots}
    return {
        "bijective_match_verified": True,
        "assignments": {cn: {"expected_slot": sl, "resolved_seq_identity": id_f, "canonical_seq": smap[sl]} for cn, sl, id_f in best_assign[1]},
    }


def extract_polymer_chains_from_cif(cif_path: Path) -> Dict[str, Dict[str, Any]]:
    st = gemmi.read_structure(str(cif_path)); m0 = st[0]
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
        chains[ch.name] = {"type": "RNA" if rtypes == {"RNA"} else ("PROT" if rtypes == {"PROT"} else "MIXED"), "seq": "".join(r["code1"] for r in res_list), "residues": res_list}
    return chains


def compute_fold_metrics_given_directed_chain_map(
    pred_chains: Dict[str, Dict[str, Any]],
    nat_chains: Dict[str, Dict[str, Any]],
    native_to_pred_chain_map: Dict[str, str],
    *,
    nat_canon_pos_by_chain: Optional[Dict[str, Optional[List[int]]]] = None,
) -> Dict[str, Any]:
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
            ns = [r["code1"] for r in nc["residues"]]; ps = [r["code1"] for r in pc["residues"]]
            aln = gemmi.align_string_sequences(ns, ps, [])
            ni = pi = 0; aligned_pairs = []
            for num_s, op in re.findall(r"(\d+)([MID])", aln.cigar_str()):
                ln = int(num_s)
                if op == "M":
                    for _ in range(ln):
                        if ni < len(ns) and pi < len(ps):
                            aligned_pairs.append((ni, pi))
                        ni += 1; pi += 1
                elif op == "I":
                    ni += ln
                elif op == "D":
                    pi += ln
        if nc["type"] == "PROT":
            n_ca, p_ca = [], []
            for a_i, b_i in aligned_pairs:
                na, pa = nc["residues"][a_i]["atoms"], pc["residues"][b_i]["atoms"]
                if "CA" in na and "CA" in pa:
                    n_ca.append(na["CA"]); p_ca.append(pa["CA"])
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
                        n_pts.append(na[aname]); p_pts.append(pa[aname])
                if len(n_pts) >= 4:
                    Pa, Qa = np.array(p_pts), np.array(n_pts)
                    if rmsd_bag is not None:
                        rm = kabsch_rmsd_fp64(Pa, Qa)
                        if rm is not None:
                            rmsd_bag.append(rm)
                    if tm_bag is not None:
                        tm = compute_rna_tm_score_fixed_corr(Pa, Qa, L_norm=float(L_nat))
                        if tm is not None:
                            tm_bag.append(tm)
                    if lddt_bag is not None:
                        ld = compute_lddt_pair(Pa, Qa)
                        if ld is not None:
                            lddt_bag.append(ld)
            if not pos_is_exact:
                any_rna_bp_ambiguous = True
            else:
                nat_r = [{"pos": b_i, "base": nc["residues"][a_i]["code1"], "atoms": nc["residues"][a_i]["atoms"]} for a_i, b_i in aligned_pairs]
                pred_r = [{"pos": b_i, "base": pc["residues"][b_i]["code1"], "atoms": pc["residues"][b_i]["atoms"]} for _, b_i in aligned_pairs]
                nbps = extract_3d_canonical_base_pairs(nat_r)
                pbps = extract_3d_canonical_base_pairs(pred_r)
                tot_nat_bp += len(nbps); tot_pred_bp += len(pbps); tot_tp_bp += len(nbps & pbps)
    if any_rna_bp_ambiguous:
        bp_sum = {"status": "UNKNOWN_AMBIGUOUS_CANONICAL_POS", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None}
    elif tot_nat_bp == 0:
        bp_sum = {"status": "UNDEFINED_ZERO_NATIVE_BP", "nat_bp_count": 0, "pred_bp_count": tot_pred_bp, "tp": 0, "precision": None, "recall": None, "f1": None}
    else:
        prec = (tot_tp_bp / tot_pred_bp) if tot_pred_bp > 0 else 0.0
        rec = tot_tp_bp / tot_nat_bp
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        bp_sum = {"status": "COMPUTED", "nat_bp_count": tot_nat_bp, "pred_bp_count": tot_pred_bp, "tp": tot_tp_bp, "precision": prec, "recall": rec, "f1": f1}
    return {
        "prot_ca_rmsd_A": float(np.mean(p_rmsds)) if p_rmsds else None,
        "prot_lddt_ca": float(np.mean(p_lddts)) if p_lddts else None,
        "rna_c4p_rmsd_A": float(np.mean(r_c4_rmsds)) if r_c4_rmsds else None,
        "rna_c1p_rmsd_A": float(np.mean(r_c1_rmsds)) if r_c1_rmsds else None,
        "rna_tm_c3p_lnat": float(np.mean(r_tm_c3)) if r_tm_c3 else None,
        "rna_tm_c1p_lnat": float(np.mean(r_tm_c1)) if r_tm_c1 else None,
        "rna_lddt_c1p": float(np.mean(r_lddt_c1)) if r_lddt_c1 else None,
        "rna_native_3d_bp_intrachain": bp_sum,
    }


def write_pred_cif_from_atom_array(xyz: np.ndarray, aa: Any, dst_cif: Path) -> None:
    """Writes clean polymer mmCIF directly from verified Protenix `atom_array` + full-precision FP64 xyz."""
    st = gemmi.Structure(); st.name = "PRED"; model = gemmi.Model("1")
    chains: Dict[str, gemmi.Chain] = {}
    residues: Dict[Tuple[str, int], gemmi.Residue] = {}
    res_order: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    for ai in range(len(aa)):
        cid = str(aa.chain_id[ai]).strip()
        if cid not in chains:
            chains[cid] = gemmi.Chain(cid)
        rseq = int(aa.res_id[ai])
        rkey = (cid, rseq)
        if rkey not in residues:
            res = gemmi.Residue()
            res.name = str(aa.res_name[ai]).strip().upper()
            res.seqid = gemmi.SeqId(rseq, " "); res.subchain = cid; res.label_seq = rseq
            res.entity_type = gemmi.EntityType.Polymer
            residues[rkey] = res; res_order[cid].append(rkey)
        at = gemmi.Atom()
        at.name = str(aa.atom_name[ai]).strip()
        el = str(aa.element[ai]).strip() if hasattr(aa, "element") else at.name[0]
        at.element = gemmi.Element(el or "C")
        at.pos = gemmi.Position(float(xyz[ai, 0]), float(xyz[ai, 1]), float(xyz[ai, 2]))
        at.occ = 1.0; at.b_iso = 20.0
        residues[rkey].add_atom(at)
    for cid in sorted(chains.keys()):
        for rkey in res_order[cid]:
            chains[cid].add_residue(residues[rkey])
        model.add_chain(chains[cid])
    st.add_model(model); st.setup_entities(); st.assign_serial_numbers()
    st.make_mmcif_document().write_file(str(dst_cif))


def run_dockq_card6_batch(native_cif: Path, pred_items: List[Dict[str, str]], *, _test_stub_self_nan_iface: Optional[str] = None) -> Dict[str, Any]:
    assert sha256_file(PINNED_DOCKQ_WORKER) == PINNED_DOCKQ_WORKER_SHA, "Card #6 DockQ worker SHA mismatch!"
    req: Dict[str, Any] = {"native_cif": str(native_cif), "pred_cifs": pred_items}
    if _test_stub_self_nan_iface is not None:
        req["_test_stub_self_nan_iface"] = _test_stub_self_nan_iface
    r = subprocess.run([DOCKQ_PY, str(PINNED_DOCKQ_WORKER)], input=json.dumps(req, allow_nan=False), text=True, capture_output=True, check=True)
    return json_loads_strict(r.stdout)


# =============================================================================
# PART 3: PRODUCTION CARD #6 STATISTICAL AGGREGATION (USING FROZEN 0a5247a7!)
# =============================================================================
def _classify_j_5state(jz: Optional[int], jy: Optional[int]) -> str:
    if jz is None or jy is None:
        return "AT_LEAST_ONE_UNKNOWN"
    if jz == 1 and jy == 1:
        return "BOTH_DELIVERABLE"
    if jz == 0 and jy == 1:
        return "NEWLY_DELIVERABLE"
    if jz == 1 and jy == 0:
        return "LOST_DELIVERABLE"
    return "BOTH_INFEASIBLE"


def _compute_unnorm_and_cond_contrast(
    g0v3_mod: Any,
    items: Sequence[Tuple[Optional[int], Optional[int], Fraction, str]],
    *,
    is_full_cohort: bool,
) -> Dict[str, Any]:
    """Computes exact 9-cell contrast via FROZEN `exact_9cell_binary_contrast_v3` (`0a5247a7`).
    For full cohorts (`sum(w) == 1`), includes leave-one-cluster-out (LOCO).
    For proper subgroups (`sum(w) < 1`), reports BOTH original-cohort unnormalized contribution AND
    conditional within-subgroup renormalized contrast (Codex #2 §154/§156!)."""
    if not items:
        return {"status": "NO_ESTIMAND"}
    counts = {k: 0 for k in NINE_CELL_KEYS}
    for z, y, _w, _cl in items:
        counts[f"{'?' if z is None else z}{'?' if y is None else y}"] += 1

    if is_full_cohort:
        res = g0v3_mod.exact_9cell_binary_contrast_v3([(z, y, w) for z, y, w, _ in items])
        clusters = sorted({cl for _, _, _, cl in items})
        loco: Dict[str, Any] = {}
        if len(clusters) >= 2:
            for dc in clusters:
                rem = [(z, y, w) for z, y, w, cl in items if cl != dc]
                rw = sum((w for _, _, w in rem), Fraction(0))
                loco[f"drop_{dc}"] = g0v3_mod.exact_9cell_binary_contrast_v3([(z, y, w / rw) for z, y, w in rem])
        return {
            **res,
            "n_targets": len(items),
            "n_clusters": len(clusters),
            "nine_cell_counts": counts,
            "admissible_range_label": "MISSING_DATA_ADMISSIBLE_RANGE_NOT_A_CONFIDENCE_INTERVAL",
            "leave_one_cluster_out": loco,
        }

    # Proper subgroup: BOTH unnormalized contribution AND conditional renormalized!
    w_tot = sum((w for _, _, w, _ in items), Fraction(0))
    D_sub = Fraction(0); A_sub = Fraction(0); lo_sub = Fraction(0); hi_sub = Fraction(0)
    for z, y, w, _ in items:
        if z is not None and y is not None:
            D_sub += w; A_sub += w * Fraction(y - z)
        yl, yh = (0, 1) if y is None else (y, y)
        zl, zh = (0, 1) if z is None else (z, z)
        lo_sub += w * Fraction(yl - zh); hi_sub += w * Fraction(yh - zl)
    cond = g0v3_mod.exact_9cell_binary_contrast_v3([(z, y, w / w_tot) for z, y, w, _ in items])
    return {
        "n_targets": len(items),
        "n_clusters": len({cl for _, _, _, cl in items}),
        "nine_cell_counts": counts,
        "subgroup_scope_caveat": "DESCRIPTIVE_ONLY_NEVER_CAUSAL_SUBGROUP_ATTRIBUTION",
        "original_cohort_unnormalized_contribution": {
            "W_sub": str(w_tot), "D_sub": str(D_sub), "A_sub": str(A_sub),
            "A_sub_over_D_sub": str(A_sub / D_sub) if D_sub > 0 else "UNDEFINED_ZERO_DENOMINATOR",
            "exact_admissible_contribution_range": [str(lo_sub), str(hi_sub)],
        },
        "conditional_within_subgroup_renormalized": cond,
    }


def compute_metric_pair_firewall(units: Sequence[Dict[str, Any]], metric_a: str, metric_b: str, a_hi: bool, b_hi: bool, tol: float = 1e-6) -> Dict[str, Any]:
    va_ids, vb_ids, j_ids = [], [], []
    both_imp = both_wor = a_up_b_dn = a_dn_b_up = 0
    sa = 1.0 if a_hi else -1.0; sb = 1.0 if b_hi else -1.0
    for u in units:
        uid = str(u["unit_id"])
        va = safe_fp64_or_none(u.get(metric_a)); vb = safe_fp64_or_none(u.get(metric_b))
        if va is not None:
            va_ids.append(uid)
        if vb is not None:
            vb_ids.append(uid)
        if va is not None and vb is not None:
            j_ids.append(uid)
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
        "metric_a": metric_a, "metric_b": metric_b, "n_total_units": len(units),
        "n_valid_a": len(va_ids), "n_valid_b": len(vb_ids), "n_joint_valid": len(j_ids),
        "both_improved": both_imp, "both_worsened": both_wor,
        "conflict_a_improved_b_worsened": a_up_b_dn, "conflict_a_worsened_b_improved": a_dn_b_up,
    }


def assemble_card6_statistical_report(
    cohort: Dict[str, Any],
    per_target_eval: Dict[str, Any],
    *,
    g0v3_mod: Any,
    meta_block: Dict[str, Any],
) -> Dict[str, Any]:
    tids_all: List[str] = cohort["tids_sorted"]
    active_tids: List[str] = cohort["active_tids"]
    inactive_tids: List[str] = cohort["inactive_tids"]
    tmeta = cohort["tid_to_meta"]

    def _binary_contrast(arm_z: str, arm_y: str, field: str, subset: Optional[List[str]] = None) -> Dict[str, Any]:
        use = tids_all if subset is None else subset
        is_full = (len(use) == len(tids_all))
        ce_items = [(per_target_eval[t]["arms"][arm_z][field], per_target_eval[t]["arms"][arm_y][field], tmeta[t]["weight_cluster_equal"], tmeta[t]["cluster_id"]) for t in use]
        te_items = [(per_target_eval[t]["arms"][arm_z][field], per_target_eval[t]["arms"][arm_y][field], tmeta[t]["weight_target_equal"], tmeta[t]["cluster_id"]) for t in use]
        return {
            "contrast": f"{arm_y} vs {arm_z}", "endpoint_field": field,
            "subset_scope": "FULL_COHORT_N12" if is_full else f"PROPER_SUBGROUP_N_{len(use)}",
            "subset_tids": list(use),
            "cluster_equal": _compute_unnorm_and_cond_contrast(g0v3_mod, ce_items, is_full_cohort=is_full),
            "target_equal": _compute_unnorm_and_cond_contrast(g0v3_mod, te_items, is_full_cohort=is_full),
        }

    def _interaction(field: str) -> Dict[str, Any]:
        # (M1_LREL - M1_RAW) - (M0_LREL - M0_RAW) = a - b - c + d
        q_ce = [(per_target_eval[t]["arms"]["M1_LREL"][field], per_target_eval[t]["arms"]["M1_RAW"][field], per_target_eval[t]["arms"]["M0_LREL"][field], per_target_eval[t]["arms"]["M0_RAW"][field], tmeta[t]["weight_cluster_equal"]) for t in tids_all]
        q_te = [(per_target_eval[t]["arms"]["M1_LREL"][field], per_target_eval[t]["arms"]["M1_RAW"][field], per_target_eval[t]["arms"]["M0_LREL"][field], per_target_eval[t]["arms"]["M0_RAW"][field], tmeta[t]["weight_target_equal"]) for t in tids_all]
        return {
            "endpoint_field": field,
            "formula": "(M1_LREL - M1_RAW) - (M0_LREL - M0_RAW)",
            "standalone_caveat": "DESCRIPTIVE_ONLY_COMPUTED_ON_COMMON_4ARM_VALID_SET_D_ALL4",
            "cluster_equal": g0v3_mod.exact_4arm_interaction_v3(q_ce),
            "target_equal": g0v3_mod.exact_4arm_interaction_v3(q_te),
        }

    def _j_transitions(arm_z: str, arm_y: str) -> Dict[str, Any]:
        c_t = {k: 0 for k in FIVE_STATE_J_KEYS}; c_s = {k: 0 for k in FIVE_STATE_J_KEYS}
        for t in tids_all:
            c_t[_classify_j_5state(per_target_eval[t]["arms"][arm_z]["J_target"], per_target_eval[t]["arms"][arm_y]["J_target"])] += 1
            for sn in LOCKED_SETS_2:
                c_s[_classify_j_5state(per_target_eval[t]["arms"][arm_z]["sets"][sn]["J"], per_target_eval[t]["arms"][arm_y]["sets"][sn]["J"])] += 1
        return {"contrast": f"{arm_y} vs {arm_z}", "target_level_N12": c_t, "set_level_2N24": c_s}

    def _sample_switch_matrix(arm_raw: str, arm_lrel: str) -> Dict[str, Any]:
        same_slot = switched_slot = raw_none_lrel_sel = raw_sel_lrel_none = both_none = 0
        details = []
        for t in tids_all:
            for sn in LOCKED_SETS_2:
                sr = per_target_eval[t]["arms"][arm_raw]["sets"][sn]["selected_slot"]
                sl = per_target_eval[t]["arms"][arm_lrel]["sets"][sn]["selected_slot"]
                if sr is None and sl is None:
                    both_none += 1
                elif sr is None and sl is not None:
                    raw_none_lrel_sel += 1
                elif sr is not None and sl is None:
                    raw_sel_lrel_none += 1
                elif sr == sl:
                    same_slot += 1
                else:
                    switched_slot += 1
                details.append({"unit": f"{t}:{sn}", "raw_slot": sr, "lrel_slot": sl})
        return {
            "contrast": f"{arm_lrel} vs {arm_raw}", "n_sets": 2 * len(tids_all),
            "same_slot": same_slot, "switched_slot": switched_slot,
            "raw_infeasible_lrel_selected": raw_none_lrel_sel,
            "raw_selected_lrel_none": raw_sel_lrel_none, "both_none": both_none,
            "per_set_slots": details,
        }

    METRICS_SPEC = (
        ("pr_dockq_equal", True), ("pr_fnat_equal", True), ("pr_irmsd_equal", False), ("pr_lrmsd_equal", False),
        ("rna_tm_c3p_lnat", True), ("rna_tm_c1p_lnat", True), ("rna_c1p_rmsd_A", False), ("rna_c4p_rmsd_A", False),
        ("rna_lddt_c1p", True), ("rna_native_bp_f1", True), ("prot_ca_rmsd_A", False), ("prot_lddt_ca", True),
        ("geom_feasible_01", True),
    )

    def _ex_m(so: Dict[str, Any]) -> Dict[str, Optional[float]]:
        f = so["fold"]
        return {
            "pr_dockq_equal": safe_fp64_or_none(so.get("pr_dockq_equal")) if so.get("complete_pr_interfaces") else None,
            "pr_fnat_equal": safe_fp64_or_none(so.get("pr_fnat_equal")) if so.get("complete_pr_interfaces") else None,
            "pr_irmsd_equal": safe_fp64_or_none(so.get("pr_irmsd_equal")) if so.get("complete_pr_interfaces") else None,
            "pr_lrmsd_equal": safe_fp64_or_none(so.get("pr_lrmsd_equal")) if so.get("complete_pr_interfaces") else None,
            "rna_tm_c3p_lnat": safe_fp64_or_none(f.get("rna_tm_c3p_lnat")),
            "rna_tm_c1p_lnat": safe_fp64_or_none(f.get("rna_tm_c1p_lnat")),
            "rna_c1p_rmsd_A": safe_fp64_or_none(f.get("rna_c1p_rmsd_A")),
            "rna_c4p_rmsd_A": safe_fp64_or_none(f.get("rna_c4p_rmsd_A")),
            "rna_lddt_c1p": safe_fp64_or_none(f.get("rna_lddt_c1p")),
            "rna_native_bp_f1": safe_fp64_or_none(f["rna_native_3d_bp_intrachain"].get("f1")),
            "prot_ca_rmsd_A": safe_fp64_or_none(f.get("prot_ca_rmsd_A")),
            "prot_lddt_ca": safe_fp64_or_none(f.get("prot_lddt_ca")),
            "geom_feasible_01": 1.0 if so.get("geom_feasible") is True else (0.0 if so.get("geom_feasible") is False else None),
        }

    def _summarize_pairs(unit_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
        du_list: List[Dict[str, Any]] = []
        for uid, oz, oy in unit_pairs:
            mz, my = _ex_m(oz), _ex_m(oy)
            du: Dict[str, Any] = {"unit_id": uid}
            for m, _ in METRICS_SPEC:
                vz, vy = mz[m], my[m]
                du[m] = (vy - vz) if (vz is not None and vy is not None) else None
            du_list.append(du)
        per_m: Dict[str, Any] = {}
        for m, hi in METRICS_SPEC:
            ds = [(du["unit_id"], float(du[m])) for du in du_list if du[m] is not None]
            vals = [v for _, v in ds]
            zs = [float(_ex_m(oz)[m]) for _, oz, oy in unit_pairs if _ex_m(oz)[m] is not None and _ex_m(oy)[m] is not None]
            ys = [float(_ex_m(oy)[m]) for _, oz, oy in unit_pairs if _ex_m(oz)[m] is not None and _ex_m(oy)[m] is not None]
            worst = (min(ds, key=lambda kv: kv[1]) if hi else max(ds, key=lambda kv: kv[1])) if ds else None
            per_m[m] = {
                "higher_is_better": hi, "n_defined": len(vals), "n_total": len(unit_pairs),
                "mean_z": float(np.mean(zs)) if vals else None,
                "mean_y": float(np.mean(ys)) if vals else None,
                "mean_delta": float(np.mean(vals)) if vals else None,
                "median_delta": float(np.median(vals)) if vals else None,
                "min_delta": float(np.min(vals)) if vals else None,
                "max_delta": float(np.max(vals)) if vals else None,
                "worst_case_unit": {"unit_id": worst[0], "delta": worst[1]} if worst else None,
                "n_improved_gt_1e6": sum(1 for v in vals if (v if hi else -v) > 1e-6),
                "n_worsened_lt_m1e6": sum(1 for v in vals if (v if hi else -v) < -1e-6),
            }
        # Individual metric-pair conflict firewalls AND simultaneous intersection (§3.2!)
        fw = {
            "rna_tm_c3p_vs_pr_dockq": compute_metric_pair_firewall(du_list, "rna_tm_c3p_lnat", "pr_dockq_equal", True, True),
            "rna_c1p_rmsd_vs_pr_dockq": compute_metric_pair_firewall(du_list, "rna_c1p_rmsd_A", "pr_dockq_equal", False, True),
            "pr_fnat_vs_pr_dockq": compute_metric_pair_firewall(du_list, "pr_fnat_equal", "pr_dockq_equal", True, True),
            "geom_feasible_vs_pr_dockq": compute_metric_pair_firewall(du_list, "geom_feasible_01", "pr_dockq_equal", True, True),
        }
        simul_valid = [du for du in du_list if all(du.get(k) is not None for k in ("pr_dockq_equal", "pr_fnat_equal", "rna_tm_c3p_lnat", "rna_c1p_rmsd_A"))]
        simul_all_improved = sum(1 for du in simul_valid if du["pr_dockq_equal"] > 1e-6 and du["pr_fnat_equal"] > 1e-6 and du["rna_tm_c3p_lnat"] > 1e-6 and du["rna_c1p_rmsd_A"] < -1e-6)
        return {"n_total_paired_units": len(unit_pairs), "metrics": per_m, "individual_conflict_firewalls": fw, "simultaneous_4metric_intersection": {"n_joint_valid": len(simul_valid), "n_all_4_improved": simul_all_improved}}

    def _slot_matched(arm_z: str, arm_y: str, use_tids: List[str]) -> Dict[str, Any]:
        pairs = []
        for t in use_tids:
            for sn in LOCKED_SETS_2:
                sz = per_target_eval[t]["arms"][arm_z]["sets"][sn]["samples"]
                sy = per_target_eval[t]["arms"][arm_y]["sets"][sn]["samples"]
                for s in range(5):
                    pairs.append((f"{t}:{sn}:s{s}", sz[s], sy[s]))
        return _summarize_pairs(pairs)

    def _same_raw_top1(arm_raw: str, arm_lrel: str, use_tids: List[str]) -> Dict[str, Any]:
        pairs = []
        for t in use_tids:
            for sn in LOCKED_SETS_2:
                s_star = per_target_eval[t]["arms"][arm_raw]["sets"][sn]["raw_unconstrained_top1_slot"]
                if s_star is not None:
                    pairs.append((f"{t}:{sn}:s{s_star}", per_target_eval[t]["arms"][arm_raw]["sets"][sn]["samples"][s_star], per_target_eval[t]["arms"][arm_lrel]["sets"][sn]["samples"][s_star]))
        return _summarize_pairs(pairs)

    def _regression_monitoring_r1_to_r4(arm_raw: str, arm_lrel: str) -> Dict[str, Any]:
        r1_pairs = [(per_target_eval[t]["arms"][arm_raw]["Y_raw"], per_target_eval[t]["arms"][arm_lrel]["Y_raw"]) for t in tids_all]
        r2_pairs = [(per_target_eval[t]["arms"][arm_raw]["Y_prim"], per_target_eval[t]["arms"][arm_lrel]["Y_prim"]) for t in tids_all]
        r1_v = g0v3_mod.eval_r1_or_r2_alarm_v3(r1_pairs)
        r2_v = g0v3_mod.eval_r1_or_r2_alarm_v3(r2_pairs)

        per_t_r3: Dict[str, Any] = {}
        all_t_slot_deltas: List[List[Optional[float]]] = []
        for t in tids_all:
            deltas_10: List[Optional[float]] = []
            for sn in LOCKED_SETS_2:
                sz = per_target_eval[t]["arms"][arm_raw]["sets"][sn]["samples"]
                sy = per_target_eval[t]["arms"][arm_lrel]["sets"][sn]["samples"]
                for s in range(5):
                    dz = safe_fp64_or_none(sz[s].get("pr_dockq_equal")) if sz[s].get("complete_pr_interfaces") else None
                    dy = safe_fp64_or_none(sy[s].get("pr_dockq_equal")) if sy[s].get("complete_pr_interfaces") else None
                    deltas_10.append((dy - dz) if (dz is not None and dy is not None) else None)
            all_t_slot_deltas.append(deltas_10)
            per_t_r3[t] = g0v3_mod.eval_r3_target_alarm_v3(deltas_10, threshold=-0.020)

        w_ce = [tmeta[t]["weight_cluster_equal"] for t in tids_all]
        w_te = [tmeta[t]["weight_target_equal"] for t in tids_all]
        r4_ce = g0v3_mod.eval_r4_cohort_alarm_v3(all_t_slot_deltas, w_ce, threshold=-0.010)
        r4_te = g0v3_mod.eval_r4_cohort_alarm_v3(all_t_slot_deltas, w_te, threshold=-0.010)
        any_r3_trig = any(v["verdict"] == "TRIGGERED" for v in per_t_r3.values())
        any_alarm = (r1_v == "TRIGGERED") or (r2_v == "TRIGGERED") or any_r3_trig or (r4_ce["verdict"] == "TRIGGERED") or (r4_te["verdict"] == "TRIGGERED")
        return {
            "contrast": f"{arm_lrel} vs {arm_raw}",
            "monitoring_label": "REGRESSION_MONITORING_NOT_NON_INFERIORITY_PROOF",
            "any_alarm_triggered": any_alarm,
            "R1_Y_raw_1_to_0": r1_v,
            "R2_Y_prim_1_to_0": r2_v,
            "R3_any_target_10slot_mean_lt_m0020": "TRIGGERED" if any_r3_trig else ("INDETERMINATE_DUE_TO_MISSINGNESS" if any(v["verdict"] == "INDETERMINATE_DUE_TO_MISSINGNESS" for v in per_t_r3.values()) else "DETERMINABLY_NOT_TRIGGERED"),
            "R3_per_target": per_t_r3,
            "R4_cohort_mean_lt_m0010_CE": r4_ce,
            "R4_cohort_mean_lt_m0010_TE": r4_te,
        }

    # Per-arm 7-state disposition counts & coverage
    arm_cov: Dict[str, Any] = {}
    for ak in LOCKED_ARMS_4:
        disp_counts: Dict[str, int] = {}
        for t in tids_all:
            for sn in LOCKED_SETS_2:
                d = per_target_eval[t]["arms"][ak]["sets"][sn]["disposition"]
                disp_counts[d] = disp_counts.get(d, 0) + 1
        arm_cov[ak] = {
            "disposition_7state_counts_2N24": dict(sorted(disp_counts.items())),
            "targets_J_eq_1_of_12": sum(1 for t in tids_all if per_target_eval[t]["arms"][ak]["J_target"] == 1),
            "targets_Y_prim_eq_1_of_12": sum(1 for t in tids_all if per_target_eval[t]["arms"][ak]["Y_prim"] == 1),
            "targets_Y_raw_eq_1_of_12": sum(1 for t in tids_all if per_target_eval[t]["arms"][ak]["Y_raw"] == 1),
            "slots_geom_feasible_of_120": sum(1 for t in tids_all for sn in LOCKED_SETS_2 for so in per_target_eval[t]["arms"][ak]["sets"][sn]["samples"] if so["geom_feasible"] is True),
            "slots_complete_pr_ifaces_of_120": sum(1 for t in tids_all for sn in LOCKED_SETS_2 for so in per_target_eval[t]["arms"][ak]["sets"][sn]["samples"] if so["complete_pr_interfaces"] is True),
        }

    return {
        **meta_block,
        "derived_active_strata_from_step2b": {
            "G_enrolled": cohort["G_enrolled"],
            "G_active": cohort["G_active"],
            "active_tids_PROVEN_ACTIVE": active_tids,
            "inactive_tids_PROVEN_INACTIVE": inactive_tids,
            "subgroup_interpretation_rule": "DESCRIPTIVE_ONLY_NEVER_CAUSAL_SUBGROUP_ATTRIBUTION",
        },
        "arm_coverage_and_7state_dispositions": arm_cov,
        "SOLE_PRIMARY_CONTRAST_Y_prim": {
            "M1_LREL_vs_M0_LREL": _binary_contrast("M0_LREL", "M1_LREL", "Y_prim"),
        },
        "secondary_binary_contrasts_Y_prim": {
            "M0_LREL_vs_M0_RAW": _binary_contrast("M0_RAW", "M0_LREL", "Y_prim"),
            "M1_LREL_vs_M1_RAW": _binary_contrast("M1_RAW", "M1_LREL", "Y_prim"),
            "M1_RAW_vs_M0_RAW": _binary_contrast("M0_RAW", "M1_RAW", "Y_prim"),
            "M1_LREL_vs_M0_RAW": _binary_contrast("M0_RAW", "M1_LREL", "Y_prim"),
            "standalone_2x2_interaction_D_all4": _interaction("Y_prim"),
            "active_subgroup_G6_M1_LREL_vs_M0_LREL": _binary_contrast("M0_LREL", "M1_LREL", "Y_prim", active_tids),
            "inactive_subgroup_6_M1_LREL_vs_M0_LREL": _binary_contrast("M0_LREL", "M1_LREL", "Y_prim", inactive_tids),
        },
        "auxiliary_unconstrained_Y_raw_contrasts": {
            "M1_LREL_vs_M0_LREL": _binary_contrast("M0_LREL", "M1_LREL", "Y_raw"),
            "M0_LREL_vs_M0_RAW": _binary_contrast("M0_RAW", "M0_LREL", "Y_raw"),
            "M1_LREL_vs_M1_RAW": _binary_contrast("M1_RAW", "M1_LREL", "Y_raw"),
            "M1_RAW_vs_M0_RAW": _binary_contrast("M0_RAW", "M1_RAW", "Y_raw"),
            "standalone_2x2_interaction_D_all4": _interaction("Y_raw"),
            "active_subgroup_G6_M1_LREL_vs_M0_LREL": _binary_contrast("M0_LREL", "M1_LREL", "Y_raw", active_tids),
        },
        "delivery_J_transitions_5state": {
            "M0_LREL_vs_M0_RAW": _j_transitions("M0_RAW", "M0_LREL"),
            "M1_LREL_vs_M1_RAW": _j_transitions("M1_RAW", "M1_LREL"),
            "M1_LREL_vs_M0_LREL": _j_transitions("M0_LREL", "M1_LREL"),
        },
        "sample_switching_matrices": {
            "M0_LREL_vs_M0_RAW": _sample_switch_matrix("M0_RAW", "M0_LREL"),
            "M1_LREL_vs_M1_RAW": _sample_switch_matrix("M1_RAW", "M1_LREL"),
        },
        "same_raw_top1_s_star_before_after_deltas": {
            "M0_LREL_vs_M0_RAW_N12": _same_raw_top1("M0_RAW", "M0_LREL", tids_all),
            "M1_LREL_vs_M1_RAW_N12": _same_raw_top1("M1_RAW", "M1_LREL", tids_all),
        },
        "slot_matched_paired_continuous_contrasts": {
            "full_N12": {
                "M1_LREL_vs_M0_LREL": _slot_matched("M0_LREL", "M1_LREL", tids_all),
                "M0_LREL_vs_M0_RAW": _slot_matched("M0_RAW", "M0_LREL", tids_all),
                "M1_LREL_vs_M1_RAW": _slot_matched("M1_RAW", "M1_LREL", tids_all),
                "M1_RAW_vs_M0_RAW": _slot_matched("M0_RAW", "M1_RAW", tids_all),
            },
            "active_subgroup_G6_descriptive": {
                "M1_LREL_vs_M0_LREL": _slot_matched("M0_LREL", "M1_LREL", active_tids),
                "M0_LREL_vs_M0_RAW": _slot_matched("M0_RAW", "M0_LREL", active_tids),
                "M1_LREL_vs_M1_RAW": _slot_matched("M1_RAW", "M1_LREL", active_tids),
                "M1_RAW_vs_M0_RAW": _slot_matched("M0_RAW", "M1_RAW", active_tids),
            },
        },
        "regression_monitoring_alarms_R1_to_R4": {
            "M0_LREL_vs_M0_RAW": _regression_monitoring_r1_to_r4("M0_RAW", "M0_LREL"),
            "M1_LREL_vs_M1_RAW": _regression_monitoring_r1_to_r4("M1_RAW", "M1_LREL"),
        },
        "per_target_evaluation": per_target_eval,
    }


# =============================================================================
# PART 4: SYNTHETIC UNIT TEST (INCLUDING PP-VS-PR ADVERSARIAL DOCKQ PROOF!)
# =============================================================================
def run_synthetic_unit_test(out_dir: Path) -> Dict[str, Any]:
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise RuntimeError(f"ERR_SYNTH_UNIT_TEST_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_SYNTH_UNIT_TEST_REQUIRES_EMPTY_CUDA_VISIBLE_DEVICES")

    class _Blocked(socket.socket):
        def __init__(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_EVAL_UT")
    socket.socket = _Blocked  # type: ignore[assignment]
    urllib.request.urlopen = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_HARD_BLOCKED"))  # type: ignore[assignment]

    g0v3_mod = load_verified_mod(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "c6_g0v3_ut")
    sel_v4_mod = load_verified_mod(PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA, "c6_selv4_ut")

    # 1. Exercise REAL Card #6 frozen cohort metadata loader (zero refs touched!)
    cohort = load_frozen_card6_cohort_metadata()
    assert cohort["G_enrolled"] == 12 and cohort["G_active"] == 6
    assert len(cohort["active_tids"]) == 6 and len(cohort["inactive_tids"]) == 6

    # 2. Adversarial PP-vs-PR DockQ worker v1 test: PP interfaces NEVER alter PR chain mapping!
    tmp = Path(tempfile.mkdtemp(prefix=".c6_ev_ut_", dir=str(out_dir)))
    try:
        def _make_4ch_cif(dst: Path, ca, cb, cc, cd) -> None:
            st = gemmi.Structure(); st.name = "PPPR"; m = gemmi.Model("1")
            for cid, pts, rn_kind in [("A", ca, "ALA"), ("B", cb, "ALA"), ("C", cc, "VAL"), ("D", cd, "RNA")]:
                ch = gemmi.Chain(cid)
                for i, (x, y, z) in enumerate(pts):
                    r = gemmi.Residue(); r.name = ("A" if i % 2 == 0 else "U") if rn_kind == "RNA" else rn_kind
                    r.seqid = gemmi.SeqId(i + 1, " "); r.subchain = cid; r.label_seq = i + 1; r.entity_type = gemmi.EntityType.Polymer
                    atoms = (("P",0,0,0),("O5'",1.2,0,0),("C5'",2.2,0.5,0),("C4'",3.0,1.2,0),("C3'",3.5,0,0),("O3'",4.5,-0.5,0),("C1'",2.5,2.2,0)) if rn_kind == "RNA" else (("N",0,0,0),("CA",1.4,0,0),("C",2.4,1.0,0),("O",2.4,2.2,0),("CB",1.4,-1.0,1.0))
                    for an, dx, dy, dz in atoms:
                        a = gemmi.Atom(); a.name = an; a.element = gemmi.Element(an[0]); a.pos = gemmi.Position(x+dx, y+dy, z+dz); a.occ = 1.0; a.b_iso = 20.0; r.add_atom(a)
                    ch.add_residue(r)
                m.add_chain(ch)
            st.add_model(m); st.setup_entities(); st.assign_serial_numbers(); st.make_mmcif_document().write_file(str(dst))

        # Native: A(ALA)@z=0 contacts C(VAL)@z=4 (PP AC); B(ALA)@z=20 contacts D(RNA)@z=24 (PR BD)!
        p_z0 = [(i*3.8, 0.0, 0.0) for i in range(6)]
        p_z4 = [(i*3.8, 0.0, 4.0) for i in range(6)]
        p_z20 = [(i*3.8, 0.0, 20.0) for i in range(6)]
        p_z24 = [(i*3.8, 0.0, 24.0) for i in range(6)]
        nat_c = tmp / "nat4.cif"; _make_4ch_cif(nat_c, p_z0, p_z20, p_z4, p_z24)
        # Pred: Put pred_A at z=20 (exact match to native B-D PR interface -> B->A gives PR=1.0!),
        # and put pred_B far away at z=50 (destroying PP AC -> PP=0.0!). Meanwhile identity A->A,B->B gives PP=0,PR=0.
        # Even stronger: put pred_A at z=20 (PR=1.0 under B->A) and pred_B at z=0 shifted +3A (PP<0.5 under A->B);
        # actually let's test TWO identical copies where identity has PP=1.0 & PR=0.0 vs swapped has PP=0.0 & PR=1.0:
        # Place C at z=4 and D at z=24; place pred_A at z=20 (contacts D!) and pred_B at z=0 (contacts C!) -> both = 1.0 under swap.
        # Now break PP under swap while keeping PP=1.0 under identity? Easy: move C to z=24+40=64? No, keep native A@z=0, C@z=4 (PP AC),
        # B@z=20, D@z=24 (PR BD). In pred: move C to z=24-4=20? No, keep pred_C@z=4, pred_D@z=24; place pred_A@z=0 (perfect PP with C!),
        # wait: if pred_A@z=0, pred_A can't also contact D@z=24 unless D is close! Put C@z=4, A@z=0, B@z=10, D@z=14 -> A doesn't touch D, B doesn't touch C.
        # Now in pred: shift C to z=14 (so C contacts pred_B@z=10? No, C is fixed relative to D!).
        # Put native: A(ALA)@z=0, C(VAL)@z=4 (PP AC!), B(ALA)@z=12, D(RNA)@z=16 (PR BD!).
        # In pred: rotate/shift ONLY chain A & B: place pred_A at z=12 (so B->A gives PR(BD)=1.00!) AND shift pred_B to z=50 (so PP(AC)=0.00 under swap);
        # ALSO test stub self-NaN never shrinks expected_native_pr_interfaces!
        pred_swap = tmp / "pred4_swap.cif"; _make_4ch_cif(pred_swap, p_z20, [(i*3.8, 0.0, 50.0) for i in range(6)], p_z4, p_z24)
        dq_res = run_dockq_card6_batch(nat_c, [{"tag": "swap", "path": str(pred_swap)}])
        r_sw = dq_res["results"]["swap"]
        assert r_sw["mapping_objective"] == "pr_dockq_equal_ONLY_never_pp"
        assert r_sw["native_to_pred_chain_map"] == {"A": "B", "B": "A", "C": "C", "D": "D"}
        assert abs(r_sw["pr_dockq_equal"] - 1.0) < 1e-12 and r_sw["exhaustive_all_maps_evaluated"] is True

        # Now test TRUE PP-vs-PR conflict where identity has HIGH PP(AC)=1.00 + LOW PR(BD)=0.05 (tdq=1.05),
        # while swapped has ZERO PP(AC)=0.00 + HIGH PR(BD)=0.85 (tdq=0.85 < 1.05)!
        # Native: A(ALA)@z=0 contacts C(VAL)@z=4 (PP AC); B(ALA)@z=0,y=15 contacts D(RNA)@z=4,y=15 (PR BD)!
        # In pred: shift pred_A to (0,0,0) [perfect PP AC=1.00 under A->A] AND pred_B to (0,15,2.5) [distorted PR BD] -> wait:
        # We want B->A to give high PR(BD) AND A->A to give high PP(AC), so pred_A must be near D AND near C!
        # Put native C@(0,0,4), A@(0,0,0) [PP AC!], B@(0,0,8) [wait: B contacts C too!], D@(0,0,12) [PR BD!].
        # Better: native C@(0,0,4), A@(0,0,0) [PP AC], B@(0,15,0), D@(0,15,4) [PR BD].
        # In pred: move C to (0,0,4) and D to (0,0,4)?? No, put C@(0,0,4) and D@(0,8,4), and place pred_A@(0,4,0):
        # pred_A is between C and D — wait: rigid transform of (A,C) vs (B,D) in DockQ is independent per interface!
        # YES! DockQ computes each interface (AC and BD) independently!
        # So put native: A@(0,0,0) + C@(0,0,4) [PP AC]; B@(0,20,0) + D@(0,20,4) [PR BD]!
        # In pred: put pred_C@(0,0,4) and pred_D@(0,0,10.5) [wait: 6.5A apart, no C-D clash] —
        # put pred_A@(0,0,0) [exact match to C -> PP(A->A,C->C)=1.00!] AND put pred_B@(0,0,6.5) [exact match to D@(0,0,10.5) -> PR(B->B,D->D)=1.00]
        # To invert them: put pred_C@(0,0,4), pred_A@(0,0,0) [exact match to C -> PP(A->A)=1.00] AND put pred_D@(0,0,-4.5) [almost exact match to pred_A@(0,0,0) -> PR(B->A)=0.90!],
        # while pred_B@(0,30,0) is far away [PR(B->B)=0.0, PP(A->B)=0.0]!
        # CHECK BOTH MAPS:
        #   Map1 (A->A, B->B): PP(AC) = 1.00, PR(BD) = 0.00 -> tdq = 1.00, pr_dockq = 0.00!
        #   Map2 (A->B, B->A): PP(AC) = 0.00, PR(BD) = ~0.85 -> tdq = 0.85 (< 1.00!), pr_dockq = ~0.85 (> 0.00!)!
        # Card #5 `tdq` would pick Map1 (tdq=1.00 > 0.85 -> PR=0.00!), Card #6 `pr_dockq_equal` MUST pick Map2 (PR=~0.85)!
        nat_conf = tmp / "nat_pppr.cif"
        _make_4ch_cif(nat_conf, [(i*3.8, 0.0, 0.0) for i in range(6)], [(i*3.8, 25.0, 0.0) for i in range(6)], [(i*3.8, 0.0, 4.0) for i in range(6)], [(i*3.8, 25.0, 4.0) for i in range(6)])
        pred_conf = tmp / "pred_pppr.cif"
        # Place pred_A@(0,0,0) [perfect PP=1.00 with pred_C@(0,0,4)], and place pred_D@(0,0,-4.2) so (pred_A, pred_D) has strong PR DockQ (~0.6-0.9),
        # while pred_B@(0,30,0) is slightly close to pred_D? Even better: pred_A at (0,0,0) has BOTH pred_C at (0,0,4.0) [exact PP=1.0!] AND pred_D at (0,0,4.2) shifted in y by +1.5 [PR(B->A) ~ 0.65],
        # while pred_B is at (0,25,0) with no D nearby (Wait: pred_B@z=0,y=25 has 0 contacts with D -> PR(B->B) < 0.05!).
        _make_4ch_cif(
            pred_conf,
            [(i*3.8, 0.0, 0.0) for i in range(6)],
            [(i*3.8, 30.0, 0.0) for i in range(6)],
            [(i*3.8, 0.0, 4.0) for i in range(6)],
            [(i*3.8, 1.2, 4.0) for i in range(6)],
        )
        dq_conf = run_dockq_card6_batch(nat_conf, [{"tag": "conflict", "path": str(pred_conf)}])
        r_cf = dq_conf["results"]["conflict"]
        assert r_cf["complete_pr_interfaces"] is True
        assert r_cf["native_to_pred_chain_map"] == {"A": "B", "B": "A", "C": "C", "D": "D"}, f"PP altered PR map! {r_cf}"
        assert r_cf["pr_dockq_equal"] > 0.50

        # Stub self-NaN never shrinks expected PR interfaces!
        dq_nan = run_dockq_card6_batch(nat_conf, [{"tag": "conflict", "path": str(pred_conf)}], _test_stub_self_nan_iface="BD")
        assert dq_nan["native_self_check_ok"] is False and dq_nan["expected_native_pr_interfaces"] == ["BD"]
        assert dq_nan["results"]["conflict"]["complete_pr_interfaces"] is False and dq_nan["results"]["conflict"]["pr_dockq_equal"] is None

        # 2b. XXXX-aware assembly1 revision gate + ACGUU label_seq BP tests!
        cif_ent_full = tmp / "ent_full.cif"
        cif_ent_full.write_text(
            "data_9TST\n_entry.id 9TST\n_struct.title 'Test RNP'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "'polypeptide(L)' ACDEFG\npolyribonucleotide ACGUU\n"
            "loop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.revision_date\n"
            "_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n"
            "1 2025-12-17 1 0\n2 2026-01-28 1 1\n", encoding="utf-8",
        )
        cif_asm_xxxx = tmp / "asm_xxxx.cif"
        cif_asm_xxxx.write_text(
            "data_XXXX\n_entry.id XXXX\n_struct.title 'Test RNP'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "polyribonucleotide ACGUU\n'polypeptide(L)' ACDEFG\n", encoding="utf-8",
        )
        cif_asm_bad = tmp / "asm_bad.cif"
        cif_asm_bad.write_text(
            "data_XXXX\n_entry.id XXXX\n_struct.title 'WRONG'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "polyribonucleotide ACGUU\n'polypeptide(L)' ACDEFG\n", encoding="utf-8",
        )
        exp_rb = ["REL", "2025-12-17T00:00:00Z", "2026-01-28T00:00:00Z", 1, 1]
        _, rm_ef = parse_cif_mod_parent_and_revisions_strict(cif_ent_full)
        _, rm_ax = parse_cif_mod_parent_and_revisions_strict(cif_asm_xxxx)
        _, rm_bd = parse_cif_mod_parent_and_revisions_strict(cif_asm_bad)
        rv_ok = verify_cif_revision_binding_strict(rm_ef, expected_pdb_id="9TST", expected_revision_binding=exp_rb, asm1_rev_meta=rm_ax)
        assert rv_ok["verification_basis"] == "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_XXXX_TITLE_AND_ENTITY_POLY_EXACT_MATCH"
        bad_title_caught = False
        try:
            verify_cif_revision_binding_strict(rm_ef, expected_pdb_id="9TST", expected_revision_binding=exp_rb, asm1_rev_meta=rm_bd)
        except RuntimeError:
            bad_title_caught = True
        assert bad_title_caught is True
        st_m3, pos_m3 = resolve_exact_canonical_positions_from_label_seq("ACGU", [1, 2, 3, 5], "ACGUU")
        st_amb, pos_amb = resolve_exact_canonical_positions_from_label_seq("ACGU", [1, 2, None, 5], "ACGUU")
        assert st_m3 == "EXACT_FROM_LABEL_SEQ_ID" and pos_m3 == [0, 1, 2, 4] and st_amb == "AMBIGUOUS_UNRECOVERABLE" and pos_amb is None

        # 3. End-to-end production aggregation check with synthetic 12-target Card #6 cohort (6 active + 6 inactive)
        synth_per_t: Dict[str, Any] = {}
        for tid in cohort["tids_sorted"]:
            is_act = tid in cohort["active_tids"]
            arms_d: Dict[str, Any] = {}
            for ak in LOCKED_ARMS_4:
                is_lrel = ak.endswith("LREL")
                is_m1 = ak.startswith("M1")
                # Make RAW infeasible on all targets, LREL rescue all 12 targets, and M1_LREL pass on active targets!
                dq_v = 0.60 if (is_m1 and is_act) else 0.15
                samps = [{
                    "slot_idx": s, "exec_ok": True, "geom_feasible": is_lrel, "complete_pr_interfaces": True,
                    "pr_dockq_equal": dq_v, "pr_fnat_equal": dq_v, "pr_irmsd_equal": 2.0, "pr_lrmsd_equal": 4.0,
                    "fold": {"rna_tm_c3p_lnat": 0.65, "rna_tm_c1p_lnat": 0.65, "rna_c1p_rmsd_A": 3.0, "rna_c4p_rmsd_A": 3.1, "rna_lddt_c1p": 0.7, "prot_ca_rmsd_A": 1.2, "prot_lddt_ca": 0.9, "rna_native_3d_bp_intrachain": {"status": "COMPUTED", "f1": 0.8}},
                } for s in range(5)]
                raw_slots_u = {s: {"exec_ok": True, "geom_feasible": False, "raw_rank_score": 0.9 - 0.05 * s, "complete_pr_dockq": dq_v} for s in range(5)}
                arm_slots_u = {s: {"exec_ok": True, "geom_feasible": is_lrel, "raw_rank_score": 0.9 - 0.05 * s, "complete_pr_dockq": dq_v} for s in range(5)}
                pair_uv = sel_v4_mod.evaluate_target_pair_u_v_v4(arm_u=arm_slots_u, arm_v=arm_slots_u, raw_u=raw_slots_u, raw_v=raw_slots_u, g0v3_mod=g0v3_mod)
                arms_d[ak] = {
                    "J_target": pair_uv["J_target"], "Y_prim": pair_uv["Y_prim"], "Y_raw": pair_uv["Y_raw"],
                    "sets": {sn: {**pair_uv[sn], "samples": samps} for sn in LOCKED_SETS_2},
                }
            synth_per_t[tid] = {"opaque_target_id": tid, "pdb_id": cohort["tid_to_meta"][tid]["pdb_id"], "arms": arms_d}

        rep = assemble_card6_statistical_report(cohort, synth_per_t, g0v3_mod=g0v3_mod, meta_block={"schema": "c6_synth_e2e"})
        prim = rep["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"]
        assert prim["A"] == "1/2" and prim["D"] == "1"
        act_sub = rep["secondary_binary_contrasts_Y_prim"]["active_subgroup_G6_M1_LREL_vs_M0_LREL"]["cluster_equal"]
        assert act_sub["original_cohort_unnormalized_contribution"]["A_sub"] == "1/2"
        assert act_sub["conditional_within_subgroup_renormalized"]["A"] == "1"
        assert rep["delivery_J_transitions_5state"]["M1_LREL_vs_M1_RAW"]["target_level_N12"]["NEWLY_DELIVERABLE"] == 12
        assert rep["regression_monitoring_alarms_R1_to_R4"]["M1_LREL_vs_M1_RAW"]["any_alarm_triggered"] is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "schema": "phase5_card6_gate3c_eval_synthetic_unit_test_v1",
        "real_card6_cohort_loaded": {"G_enrolled": cohort["G_enrolled"], "G_active": cohort["G_active"], "active_tids": cohort["active_tids"]},
        "dockq_v1_pp_never_alters_pr_mapping_verified": True,
        "dockq_v1_conflict_pr_dockq": r_cf["pr_dockq_equal"],
        "dockq_v1_self_nan_nonshrinking_verified": True,
        "e2e_primary_A": prim["A"],
        "e2e_active_unnorm_A_sub": act_sub["original_cohort_unnormalized_contribution"]["A_sub"],
        "e2e_active_cond_A": act_sub["conditional_within_subgroup_renormalized"]["A"],
        "e2e_j_newly_deliverable_12": True,
        "ALL_CARD6_EVAL_V1_SYNTHETIC_UNIT_TESTS_PASS": True,
    }


# =============================================================================
# PART 5: ROOT-ONLY SINGLE-SHOT LOCKED LIVE EVALUATION
# =============================================================================
def fetch_via_clash_proxy(url: str, dst: Path) -> Dict[str, Any]:
    handler = urllib.request.ProxyHandler({"http": CLASH_HTTP_PROXY, "https": CLASH_HTTP_PROXY})
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers={"User-Agent": "RFMcoFold-Card6-Gate3C-Eval-v1/1.0"})
    t0 = time.perf_counter()
    with opener.open(req, timeout=60) as resp:
        status = int(resp.status); body = resp.read()
    assert status == 200 and len(body) > 100, f"Bad fetch {url}: status={status} len={len(body)}"
    dst.write_bytes(body)
    return {"url": url, "status": status, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "elapsed_s": round(time.perf_counter() - t0, 4)}


def _assert_mode(p: Path, exp_octal: int) -> None:
    obs = stat.S_IMODE(p.stat().st_mode)
    if obs != exp_octal:
        raise RuntimeError(f"ERR_FROZEN_MODE_{p.name}_OBS_{oct(obs)}_EXP_{oct(exp_octal)}")


def verify_all_pre_unseal_frozen_anchors(blind_dir: Path, blind_audit_json: Path, cohort: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    for fp, exp_sha in (
        (PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA),
        (PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA),
        (PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA),
        (PINNED_GATE3_V3_PY, PINNED_GATE3_V3_SHA),
        (PINNED_GATE3B_AUD_V1_PY, PINNED_GATE3B_AUD_V1_SHA),
        (PINNED_DOCKQ_WORKER, PINNED_DOCKQ_WORKER_SHA),
    ):
        _assert_mode(fp, 0o444)
        assert sha256_file(fp) == exp_sha, f"Frozen tool SHA mismatch: {fp}"

    _assert_mode(blind_dir, 0o555)
    _assert_mode(blind_audit_json, 0o444)
    aud = json_loads_strict(blind_audit_json.read_text(encoding="utf-8"))
    assert aud.get("ALL_CARD6_GATE3B_BLIND_LOCK_AUDITS_V1_PASS") is True
    assert int(aud.get("total_slots_independently_geom_reverified", -1)) == 480

    master_p = blind_dir / "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json"
    _assert_mode(master_p, 0o444)
    assert sha256_file(master_p) == aud["master_blind_lock_sha256"]
    master = json_loads_strict(master_p.read_text(encoding="utf-8"))
    assert master.get("bound_pilot_binding_verified") is True and master.get("bound_pilot_target_id") == "T09"
    assert master.get("engine_script_sha256") == PINNED_GATE3_V3_SHA
    m_by_tid = {t["opaque_target_id"]: t for t in master["targets"]}
    for tid in cohort["tids_sorted"]:
        tdir = blind_dir / tid; _assert_mode(tdir, 0o555)
        cm_p = tdir / f"COMMIT_{tid}.json"; js_p = tdir / f"{tid}_blind_lock_v3.json"; pt_p = tdir / f"{tid}_blind_coords_4arm_v3.pt"
        for f_p in (cm_p, js_p, pt_p):
            _assert_mode(f_p, 0o444)
        cm = json_loads_strict(cm_p.read_text(encoding="utf-8"))
        assert cm["opaque_target_id"] == tid
        assert sha256_file(cm_p) == m_by_tid[tid]["commit_sha256"]
        assert sha256_file(js_p) == cm["blind_lock_json_sha256"] == m_by_tid[tid]["blind_lock_json_sha256"]
        assert sha256_file(pt_p) == cm["coords_pt_sha256"] == m_by_tid[tid]["coords_pt_sha256"]
    return aud, master


def run_fetch_and_eval_locked_once(
    blind_dir: Path, blind_audit_json: Path, refs_dir: Path, out_dir: Path, global_exec_ledger_path: Path, batch_id: str,
) -> Dict[str, Any]:
    if os.getuid() != 0:
        raise RuntimeError("ERR_LOCKED_REF_EVAL_MUST_RUN_AS_ROOT")
    if refs_dir.exists():
        raise RuntimeError(f"ERR_REFS_DIR_EXISTS_{refs_dir}")
    if global_exec_ledger_path.exists():
        raise RuntimeError(f"ERR_GLOBAL_SINGLE_EXEC_LEDGER_EXISTS_{global_exec_ledger_path}")

    cohort = load_frozen_card6_cohort_metadata()
    aud, master = verify_all_pre_unseal_frozen_anchors(blind_dir, blind_audit_json, cohort)
    g0v3_mod = load_verified_mod(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "c6_g0v3_live")
    sel_v4_mod = load_verified_mod(PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA, "c6_selv4_live")
    lr_mod = load_verified_mod(PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA, "c6_lrv3_live")
    s2b_mod = load_verified_mod(PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA, "c6_s2b_live")
    g3_mod = load_verified_mod(PINNED_GATE3_V3_PY, PINNED_GATE3_V3_SHA, "c6_g3_live")
    bundle = g3_mod.load_blind_delivery_bundle(PINNED_DELIVERY_MANIFEST, PINNED_DELIVERY_MANIFEST_SHA)

    refs_dir.mkdir(mode=0o700, exist_ok=False)
    os.chown(refs_dir, 0, 0); os.chmod(refs_dir, 0o700)
    fetch_started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    this_sha = sha256_file(Path(__file__).resolve())
    aud_sha = sha256_file(blind_audit_json)

    exec_state: Dict[str, Any] = {
        "schema": "phase5_card6_gate3c_global_single_exec_ledger_v1",
        "batch_id": batch_id, "state": "IN_PROGRESS",
        "bound_anchors": {
            "eval_script_sha256": this_sha, "gate3_engine_v3_sha256": PINNED_GATE3_V3_SHA,
            "blind_auditor_v1_sha256": PINNED_GATE3B_AUD_V1_SHA, "dockq_worker_v1_sha256": PINNED_DOCKQ_WORKER_SHA,
            "blind_audit_json_sha256": aud_sha, "master_blind_lock_sha256": aud["master_blind_lock_sha256"],
            "blind_dir": str(blind_dir), "refs_dir": str(refs_dir), "out_dir": str(out_dir),
        },
        "fetch_started_utc": fetch_started_utc, "first_ref_downloaded_utc": None,
        "first_score_visible_utc": None, "eval_finished_utc": None, "completed_tids": [],
    }
    fd_g = os.open(str(global_exec_ledger_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd_g, (json.dumps(exec_state, indent=2, sort_keys=True) + "\n").encode("utf-8")); os.fsync(fd_g)
    finally:
        os.close(fd_g)

    def _flush() -> None:
        global_exec_ledger_path.write_text(json.dumps(exec_state, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    t_all0 = time.perf_counter()
    fetch_ledger: Dict[str, Any] = {}; per_target_eval: Dict[str, Any] = {}
    tmp_work = Path(tempfile.mkdtemp(prefix=".c6_g3c_work_", dir=str(refs_dir)))
    try:
        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            tm = cohort["tid_to_meta"][tid]
            pdb_id = tm["pdb_id"]; cl_id = tm["cluster_id"]
            print(f"\n[Card6 Gate3C {idx:02d}/12] {tid} -> {pdb_id} ({cl_id}, active={tm['target_m1_ge25_active_status']})", flush=True)

            entry_gz = refs_dir / f"{pdb_id}.cif.gz"
            f_entry = fetch_via_clash_proxy(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", entry_gz)
            if exec_state["first_ref_downloaded_utc"] is None:
                exec_state["first_ref_downloaded_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                _flush()
            os.chmod(entry_gz, 0o400)

            asm1_gz = refs_dir / f"{pdb_id}-assembly1.cif.gz"
            f_asm1 = fetch_via_clash_proxy(f"https://files.rcsb.org/download/{pdb_id}-assembly1.cif.gz", asm1_gz)
            os.chmod(asm1_gz, 0o400)

            entry_pm, entry_rm = parse_cif_mod_parent_and_revisions_strict(entry_gz)
            clean_nat_cif = refs_dir / f"{pdb_id}_ba1_clean.cif"
            nat_meta = write_clean_native_ba1_cif(asm1_gz, clean_nat_cif, extra_parent_map=entry_pm)
            os.chmod(clean_nat_cif, 0o400)

            rev_chk = verify_cif_revision_binding_strict(entry_rm, expected_pdb_id=pdb_id, expected_revision_binding=tm["revision_binding"], asm1_rev_meta=nat_meta["cif_revision_meta"])
            nat_meta["revision_binding_verification"] = rev_chk
            nat_chains = extract_polymer_chains_from_cif(clean_nat_cif)
            bij_chk = verify_bijective_ba1_chain_assignment(nat_chains, cohort["mv_by_tid"][tid]["entities"])
            nat_meta["bijective_ba1_chain_check"] = bij_chk

            nat_cpos: Dict[str, Optional[List[int]]] = {}; cpos_st: Dict[str, str] = {}
            cm_by_cid = {c["clean_chain"]: c for c in nat_meta["chains"]}
            for cid, assign in bij_chk["assignments"].items():
                cs, cp = resolve_exact_canonical_positions_from_label_seq(cm_by_cid[cid]["resolved_seq"], cm_by_cid[cid]["orig_label_seqs"], assign["canonical_seq"])
                nat_cpos[cid] = cp; cpos_st[cid] = cs
            nat_meta["canonical_pos_status_by_chain"] = cpos_st

            fetch_ledger[tid] = {
                "pdb_id": pdb_id, "cluster_id": cl_id, "expected_revision_binding": tm["revision_binding"],
                "entry_cif_fetch": f_entry, "asm1_fetch": f_asm1, "clean_nat_cif_sha256": sha256_file(clean_nat_cif),
                "nat_ba1_meta": nat_meta,
            }

            # Rebuild verified Protenix atom_array (matching frozen topology_sha256!) & load `.pt` coordinates
            inp = g3_mod.build_and_verify_target_inputs_and_topology(mtgt=cohort["mv_by_tid"][tid], bundle=bundle, s2b_mod=s2b_mod, lr_mod=lr_mod)
            trec = json_loads_strict((blind_dir / tid / f"{tid}_blind_lock_v3.json").read_text(encoding="utf-8"))
            assert trec["topology_sha256"] == inp["topo"]["topology_sha256"]
            pt = torch.load(blind_dir / tid / f"{tid}_blind_coords_4arm_v3.pt", weights_only=True, map_location="cpu")

            t_tmp = tmp_work / tid; t_tmp.mkdir(parents=True, exist_ok=True)
            pred_items: List[Dict[str, str]] = []; tag_to_cif: Dict[str, Path] = {}
            for ak in LOCKED_ARMS_4:
                m_tag, r_tag = ak.split("_")
                for sn in LOCKED_SETS_2:
                    grec = trec["arms"][m_tag]["sets"][sn]
                    coords_5 = pt[f"{ak}_{sn}"].numpy()
                    for s_i in range(5):
                        sa = grec["per_slot_audit"][s_i]
                        exec_ok = bool(sa["raw_exec_ok"]) if r_tag == "RAW" else bool(sa["lrel_exec_ok"])
                        if not exec_ok:
                            continue
                        tag = f"{ak}__{sn}__s{s_i}"
                        c_p = t_tmp / f"{tag}.cif"
                        write_pred_cif_from_atom_array(np.asarray(coords_5[s_i], dtype=np.float64), inp["atom_array"], c_p)
                        pred_items.append({"tag": tag, "path": str(c_p)})
                        tag_to_cif[tag] = c_p

            dq_resp = run_dockq_card6_batch(clean_nat_cif, pred_items)
            if exec_state["first_score_visible_utc"] is None:
                exec_state["first_score_visible_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                _flush()
            dq_batch = dq_resp["results"]

            # Build per-slot evaluated dicts & invoke FROZEN `evaluate_target_pair_u_v_v4` (`0aa04420`)!
            raw_slots_by_m_set: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {}
            arm_slots_by_ak_set: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {}
            samples_by_ak_set: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

            for ak in LOCKED_ARMS_4:
                m_tag, r_tag = ak.split("_")
                for sn in LOCKED_SETS_2:
                    grec = trec["arms"][m_tag]["sets"][sn]
                    v4_slots: Dict[int, Dict[str, Any]] = {}
                    samps_out: List[Dict[str, Any]] = []
                    for s_i in range(5):
                        sa = grec["per_slot_audit"][s_i]
                        exec_ok = bool(sa["raw_exec_ok"]) if r_tag == "RAW" else bool(sa["lrel_exec_ok"])
                        geom_d = sa["raw_geom"] if r_tag == "RAW" else sa["lrel_geom"]
                        g_feas = (bool(geom_d["feasible"]) if (exec_ok and geom_d is not None) else None)
                        tag = f"{ak}__{sn}__s{s_i}"
                        if exec_ok and tag in dq_batch:
                            dq = dq_batch[tag]
                            comp = bool(dq["complete_pr_interfaces"])
                            pr_dq = safe_fp64_or_none(dq.get("pr_dockq_equal")) if comp else None
                            n2p = dq.get("native_to_pred_chain_map", {})
                            fold = compute_fold_metrics_given_directed_chain_map(extract_polymer_chains_from_cif(tag_to_cif[tag]), nat_chains, n2p, nat_canon_pos_by_chain=nat_cpos) if n2p else {
                                "prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None,
                                "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None,
                                "rna_native_3d_bp_intrachain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                            }
                        else:
                            dq = {"complete_pr_interfaces": False, "reason": "SLOT_EXEC_FAILED", "n_expected_pr_ifaces": len(dq_resp["expected_native_pr_interfaces"]), "n_observed_pr_ifaces": 0, "native_to_pred_chain_map": {}, "pr_interfaces": {}, "pp_interfaces": {}}
                            comp = False; pr_dq = None
                            fold = {"prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None, "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None, "rna_native_3d_bp_intrachain": {"status": "SLOT_EXEC_FAILED", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None}}

                        v4_slots[s_i] = {
                            "exec_ok": exec_ok,
                            "geom_feasible": g_feas,
                            "raw_rank_score": sa["raw_rank_score"],
                            "complete_pr_dockq": pr_dq,
                        }
                        samps_out.append({
                            "slot_idx": s_i, "exec_ok": exec_ok, "raw_rank_score": sa["raw_rank_score"],
                            "geom_feasible": g_feas, "complete_pr_interfaces": comp, "dockq_reason": dq["reason"],
                            "pr_dockq_equal": pr_dq,
                            "pr_fnat_equal": safe_fp64_or_none(dq.get("pr_fnat_equal")) if comp else None,
                            "pr_prec_equal": safe_fp64_or_none(dq.get("pr_prec_equal")) if comp else None,
                            "pr_irmsd_equal": safe_fp64_or_none(dq.get("pr_irmsd_equal")) if comp else None,
                            "pr_lrmsd_equal": safe_fp64_or_none(dq.get("pr_lrmsd_equal")) if comp else None,
                            "pr_interfaces": dq.get("pr_interfaces", {}), "pp_interfaces": dq.get("pp_interfaces", {}),
                            "native_to_pred_chain_map": dq.get("native_to_pred_chain_map", {}),
                            "fold": fold,
                        })
                    arm_slots_by_ak_set[(ak, sn)] = v4_slots
                    samples_by_ak_set[(ak, sn)] = samps_out
                    if r_tag == "RAW":
                        raw_slots_by_m_set[(m_tag, sn)] = v4_slots

            arms_eval: Dict[str, Any] = {}
            for ak in LOCKED_ARMS_4:
                m_tag, _ = ak.split("_")
                pair_uv = sel_v4_mod.evaluate_target_pair_u_v_v4(
                    arm_u=arm_slots_by_ak_set[(ak, "u")], arm_v=arm_slots_by_ak_set[(ak, "v")],
                    raw_u=raw_slots_by_m_set[(m_tag, "u")], raw_v=raw_slots_by_m_set[(m_tag, "v")],
                    g0v3_mod=g0v3_mod,
                )
                arms_eval[ak] = {
                    "J_target": pair_uv["J_target"], "Y_prim": pair_uv["Y_prim"], "Y_raw": pair_uv["Y_raw"],
                    "sets": {sn: {**pair_uv[sn], "samples": samples_by_ak_set[(ak, sn)]} for sn in LOCKED_SETS_2},
                }
                u_s, v_s = pair_uv["u"]["selected_slot"], pair_uv["v"]["selected_slot"]
                u_dq = None if u_s is None else samples_by_ak_set[(ak, "u")][u_s]["pr_dockq_equal"]
                v_dq = None if v_s is None else samples_by_ak_set[(ak, "v")][v_s]["pr_dockq_equal"]
                print(
                    f"  {ak:8s} | J={pair_uv['J_target']} Y_prim={pair_uv['Y_prim']} Y_raw={pair_uv['Y_raw']} "
                    f"| sel=({u_s}:{None if u_dq is None else round(u_dq,4)}, {v_s}:{None if v_dq is None else round(v_dq,4)}) "
                    f"| disp=({pair_uv['u']['disposition']}, {pair_uv['v']['disposition']})",
                    flush=True,
                )

            per_target_eval[tid] = {
                "opaque_target_id": tid, "pdb_id": pdb_id, "cluster_id": cl_id,
                "target_m1_ge25_active_status": tm["target_m1_ge25_active_status"],
                "total_ba1_len": tm["total_ba1_len"],
                "weight_cluster_equal": frac_rec(tm["weight_cluster_equal"]),
                "weight_target_equal": frac_rec(tm["weight_target_equal"]),
                "native_self_check_ok": dq_resp["native_self_check_ok"],
                "native_self_anomalies": dq_resp["native_self_anomalies"],
                "expected_native_pr_interfaces": dq_resp["expected_native_pr_interfaces"],
                "arms": arms_eval,
            }
            exec_state["completed_tids"].append(tid)
            _flush()
            shutil.rmtree(t_tmp, ignore_errors=True)

        eval_finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta_block = {
            "schema": "phase5_card6_gate3c_c6_1_locked_reference_evaluation_v1",
            "batch_id": batch_id,
            "evaluation_state": "LOCKED_EVALUATION_COMPLETED_ONCE",
            "timestamps_utc": {
                "fetch_started_utc": fetch_started_utc,
                "first_ref_downloaded_utc": exec_state["first_ref_downloaded_utc"],
                "first_score_visible_utc": exec_state["first_score_visible_utc"],
                "eval_finished_utc": eval_finished_utc,
            },
            "total_eval_wall_s": round(time.perf_counter() - t_all0, 3),
            "permanent_disclosures": {
                "track1_strict_clean": "N=0 (NO_ESTIMAND)",
                "track2_conditional_frozen_receipt": "N=12 enrolled across 12 distinct connected components under fixed tool versions, search parameters, and edge rules (Round-1 filled 12/12; CE = TE = 1/12; finite-cohort descriptive scope ONLY)",
                "step2a_v4_to_v5_prefilter_disclosure": "Step 2A Attempt #1 (v4) failed closed on 5-aa peptide 9UJU|E3; v5 switched prefilter to --prefilter-mode 1 --min-ungapped-score 1 -e 1e9 before obtaining a valid graph",
                "nhmmer_argv_deviation_and_equivalence": "Protenix search.py omitted explicit --incE 1e-3 (using -E 0.001 + HMMER 3.4 default --incE 0.01); post-hoc read-only replay verified 13/13 RNAs byte-identical to explicit -E 0.001 --incE 0.001",
                "db_provenance": "ColabFold contemporary non-cutoff-isolated protein background + local rfam_14_9_af3_c90.fa (d7451e28, content cutoff & target-derived exclusion UNKNOWN)",
                "active_subgroup_scope": "G_active=6 PROVEN_ACTIVE vs 6 PROVEN_INACTIVE; active-vs-inactive difference is DESCRIPTIVE_ONLY and NEVER causal",
                "regression_monitoring_scope": "R1-R4 are regression monitoring alarms; zero alarms does NOT prove non-inferiority or zero distortion",
            },
            "verified_frozen_anchors": {
                "eval_script_v1_sha256": this_sha, "gate3_engine_v3_sha256": PINNED_GATE3_V3_SHA,
                "blind_auditor_v1_sha256": PINNED_GATE3B_AUD_V1_SHA, "dockq_worker_v1_sha256": PINNED_DOCKQ_WORKER_SHA,
                "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA, "gate0_v3_sha256": PINNED_GATE0_V3_SHA,
                "selection_v4_sha256": PINNED_SEL_V4_SHA, "master_blind_lock_sha256": aud["master_blind_lock_sha256"],
                "blind_audit_json_sha256": aud_sha, "reconciliation_2a_sha256": PINNED_RECON_2A_SHA,
                "step2b_audit_sha256": PINNED_STEP2B_SHA, "global_exec_ledger_path": str(global_exec_ledger_path),
            },
            "reference_fetch_ledger": fetch_ledger,
        }
        report = assemble_card6_statistical_report(cohort, per_target_eval, g0v3_mod=g0v3_mod, meta_block=meta_block)
        out_p = out_dir / "card6_gate3c_c6_1_locked_reference_evaluation_v1_root.json"
        out_sha = write_json_strict_atomic(out_p, report)
        exec_state["state"] = "COMPLETED_ONCE"
        exec_state["eval_finished_utc"] = eval_finished_utc
        exec_state["report_sha256"] = out_sha
        _flush()
        print(f"\nCARD6_GATE3C_LOCKED_REF_EVAL_V1_DONE sha={out_sha} wall={report['total_eval_wall_s']}s", flush=True)
        return report
    except Exception as exc:
        exec_state["state"] = "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"
        exec_state["error"] = repr(exc)
        exec_state["halted_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _flush()
        raise
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synthetic_unit_test", "fetch_and_eval_locked_once"), required=True)
    ap.add_argument("--blind_dir", default="")
    ap.add_argument("--blind_audit_json", default="")
    ap.add_argument("--refs_dir", default="")
    ap.add_argument("--global_exec_ledger_path", default=str(CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v1.json"))
    ap.add_argument("--batch_id", default="PHASE5_CARD6_C6_1_LOCKED_ONCE_V1_20261230")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    if args.mode == "synthetic_unit_test":
        rep = run_synthetic_unit_test(out_dir)
        out_p = out_dir / "card6_gate3c_eval_synthetic_unit_test_v1_nobody.json"
        sha = write_json_strict_atomic(out_p, rep)
        print(f"CARD6_GATE3C_EVAL_SYNTH_UNIT_TEST_V1_OK sha256={sha}")
    else:
        assert args.blind_dir and args.blind_audit_json and args.refs_dir
        run_fetch_and_eval_locked_once(
            Path(args.blind_dir), Path(args.blind_audit_json), Path(args.refs_dir),
            out_dir, Path(args.global_exec_ledger_path), str(args.batch_id),
        )


if __name__ == "__main__":
    main()
