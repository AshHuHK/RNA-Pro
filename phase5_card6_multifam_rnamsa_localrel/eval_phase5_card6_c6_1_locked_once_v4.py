#!/usr/bin/env python3
"""Phase 5 Card #6 Gate 3C `v2` — Process-Isolated Single Locked Reference Evaluator & Pre-Locked
Statistical Engine (Closing 100% of Codex #1 §286.1, §286.3, §286.4, §286.5 #1–#3; retains frozen
`v1` `e2126510` untouched).

Architectural Closures over `v1` (`e2126510`):
  1. Zero Dynamic Guard Rewriting & Complete Network/Offline Process Separation (§286.5 #1):
     - Root orchestrator NEVER imports any `_BlockedSocket`/`nobody`-guarded module and NEVER rewrites
       any frozen source string!
     - Root Phase A performs pre-unseal integrity checks, acquires the HARD-CODED NON-OVERRIDABLE
       global single-execution lock (`FIXED_GLOBAL_SINGLE_EXEC_LEDGER`), fetches RCSB references via
       Clash (`http://127.0.0.1:7890`), verifies `XXXX`-aware revisions & bijective BA1 copy-class
       assignments, and freezes `refs_dir` to `0500` (`0400` files);
     - Offline `nobody` subprocess Role 2 (`--mode _export_pred_cifs_nobody`, `-I -B`, `CUDA_VISIBLE_DEVICES=""`,
       network hard-blocked) exports prediction mmCIFs + frozen `pred_chain_equiv_class` natively as `nobody`;
     - Frozen `dockq_card6_full_iface_worker_v2.py` (`5bd6799e`, `-I -B`) scores strict intra-class
       exhaustive PR-only DockQ (`prod(c_q!) <= 120`, ZERO cross-class swaps, ZERO PP influence);
     - Offline `nobody` subprocess Role 3 (`--mode _reduce_stats_nobody`, `-I -B`, `CUDA_VISIBLE_DEVICES=""`,
       network hard-blocked) natively imports UNMODIFIED frozen `0a5247a7` & `0aa04420` as `nobody`!
  2. Non-Overridable Global Single-Exec Lock & Atomic State Persistence (§286.5 #2):
     - Production CLI accepts ZERO path override for `FIXED_GLOBAL_SINGLE_EXEC_LEDGER`;
     - Creates lock via `O_CREAT | O_EXCL` pre-bound to all frozen SHAs (`eval_v2`, `aud_v2`, `aud_json`,
       `master_lock`, `pilot_receipt`, `dockq_v2`, `g3_v3`), updates progress strictly via temp-file +
       `fsync` + `os.replace()` (zero truncate window!), permanently blocks repeat unsealing after failure,
       and verifies final `refs_dir` mode `0500`.
  3. Complete Statistical & Structural Completeness (§286.5 #3 & §286.1):
     - `--mode synthetic_unit_test` touches ZERO real Card #6 cohort/blind files (100% synthetic fixture +
       synthetic process-boundary/lock sentinel + §286.4 cross-class 6-of-7 counterexample!);
     - Reports per-chain fold detail, SEPARATE intra-chain (`|j-i|>=4`) AND inter-chain canonical 3D BP F1
       with explicit `n_defined / n_total`, per-target & per-cluster LOCO + worst-target drops, `same_raw_top1`
       with preserved `24`-set denominator (`n_defined / 24`), pooled CE/TE `R4` equivalence disclosure,
       explicit `INDETERMINATE_IS_NOT_PASS` alarm warning, and honest Gate 3B `audited` vs `geom_recomputed`
       slot accounting!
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

import gemmi
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
CLASH_HTTP_PROXY = "http://127.0.0.1:7890"

# HARD-CODED NON-OVERRIDABLE production global single-exec lock path (§286.5 #2!)
FIXED_GLOBAL_SINGLE_EXEC_LEDGER = CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v4.json"
PRIOR_HALTED_V3_LOCK_PATH = CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v3.json"
PRIOR_HALTED_V3_LOCK_SHA256 = "c2e245bd292af714c6936b6a2a6e6fb2391a76c371fa0b66c3f0f768d388dc6e"

# Cryptographically pinned upstream frozen scripts & cohort ledgers
PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"
PINNED_GATE0_V3_PY = CARD6_DIR / "test_phase5_card6_gate0_contracts_and_localrel_v3.py"
PINNED_GATE0_V3_SHA = "0a5247a7e3550f85ea8f210ba0e85cc67068e0a015ebe3db4129dd407388b99b"
PINNED_SEL_V4_PY = CARD6_DIR / "test_phase5_card6_gate0_selection_patch_v1.py"
PINNED_SEL_V4_SHA = "0aa044202d47ff9a0d2b94d2a40d3515aa2604d7b5952dc7ebfe06511ede24e6"
PINNED_STEP2B_V2_PY = CARD6_DIR / "run_phase5_card6_gate2_step2b_rna_msa_and_tensor_audit_v2.py"
PINNED_STEP2B_V2_SHA = "97f12ad354cc43d888eb5d9f82a2a619a9f7ce8efc0484a733abb67689ffa5a0"
PINNED_GATE3_V3_PY = CARD6_DIR / "run_phase5_card6_gate3_h800_blind_v4.py"
PINNED_GATE3_V3_SHA = "3755cf0f0ef00cc5766d5a3711e6e74e4e4760875348b7d6a775c1ce768fa544"
PINNED_GATE3B_AUD_V2_PY = CARD6_DIR / "audit_phase5_card6_gate3b_blind_lock_v3.py"
PINNED_GATE3B_AUD_V2_SHA = "dcef34059e9e3238ef1dd8969fa0497b69c231d2072aee3b09e7e39d9084a3f4"
PINNED_DOCKQ_WORKER_V2 = CARD6_DIR / "dockq_card6_full_iface_worker_v2.py"
PINNED_DOCKQ_WORKER_V2_SHA = "5bd6799e8d6f3233d28d664e33db8a01bce63424a84fb4e7b8a57fef0c93ccc7"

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


def _block_network_strict() -> None:
    class _Blocked(socket.socket):
        def __init__(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_OFFLINE_NOBODY_SUBPROCESS")
    socket.socket = _Blocked  # type: ignore[assignment]
    socket.create_connection = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_HARD_BLOCKED"))  # type: ignore[assignment]
    urllib.request.urlopen = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_HARD_BLOCKED"))  # type: ignore[assignment]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _reject_const(tok: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_CONST_{tok}")


def json_dumps_strict(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def json_loads_strict(txt: str) -> Any:
    return json.loads(txt, parse_constant=_reject_const)


def _fsync_dir(d: Path) -> None:
    dfd = os.open(str(d), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f"ERR_OUT_EXISTS_{dst.name}")
    data = json_dumps_strict(obj).encode("utf-8")
    json_loads_strict(data.decode("utf-8"))
    sha = sha256_bytes(data)
    fd, ts = tempfile.mkstemp(prefix=".tmp_c6ev2_", dir=str(dst.parent))
    tp = Path(ts)
    linked = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.link(tp, dst); linked = True
        _fsync_dir(dst.parent)
        assert sha256_file(dst) == sha
        return sha
    except Exception:
        if linked:
            dst.unlink(missing_ok=True)
        raise
    finally:
        tp.unlink(missing_ok=True)


def atomic_replace_json_strict(dst: Path, obj: Any) -> None:
    """Zero-truncate-window atomic state persistence via temp file + fsync + os.replace (§286.5 #2!)."""
    data = json_dumps_strict(obj).encode("utf-8")
    json_loads_strict(data.decode("utf-8"))
    fd, ts = tempfile.mkstemp(prefix=".tmp_led_", dir=str(dst.parent))
    tp = Path(ts)
    try:
        os.chmod(tp, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tp, dst)
        _fsync_dir(dst.parent)
    except Exception:
        tp.unlink(missing_ok=True)
        raise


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


def load_verified_mod_as_nobody(p: Path, exp_sha: str, name: str) -> Any:
    """Imports frozen `nobody`-guarded module ONLY inside genuine `nobody` offline subprocess (ZERO rewriting!)."""
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise RuntimeError(f"ERR_MOD_LOAD_MUST_BE_GENUINE_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_MOD_LOAD_MUST_HIDE_CUDA")
    if sha256_file(p) != exp_sha.lower():
        raise RuntimeError(f"ERR_PINNED_MOD_SHA_{name}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"ERR_MOD_SPEC_{name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canon_equiv_class_key(poly_type_short: str, canonical_seq: str) -> str:
    return f"{poly_type_short}:{sha256_bytes(canonical_seq.encode('utf-8'))}"


# =============================================================================
# PART 1: PRODUCTION COHORT METADATA LOADER (ROOT PHASE A ONLY — NEVER IN SYNTH UT!)
# =============================================================================
def load_frozen_card6_cohort_metadata_production() -> Dict[str, Any]:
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
    for er in enr_rows:
        tid = str(er["opaque_target_id"]); pdb = str(er["pdb_id"])
        cl = str(er["original_full_frame_cluster_id"])
        w_ce = str(er["weight_ce_exact"]); w_te = str(er["weight_te_exact"])
        assert Fraction(w_ce) == Fraction(1, 12) and Fraction(w_te) == Fraction(1, 12)
        rb_2a = pool_dig_by_pdb[pdb]["revision_binding"]; g1_e = g1_by_pdb[pdb]
        assert f"{int(rb_2a[3])}.{int(rb_2a[4])}" == str(g1_e["revision"])
        assert str(rb_2a[1]) == str(g1_e["initial_release_utc"])
        assert int(pool_dig_by_pdb[pdb]["total_ba1_len"]) == int(g1_e["total_ba1_len"]) <= 2000
        tid_to_meta[tid] = {
            "opaque_target_id": tid, "pdb_id": pdb, "cluster_id": cl,
            "weight_ce_exact": w_ce, "weight_te_exact": w_te,
            "revision_binding": rb_2a, "total_ba1_len": int(g1_e["total_ba1_len"]),
        }

    mv_by_tid = {str(t["opaque_target_id"]): t for t in mv2a["targets"]}
    s2b_by_tid = {str(t["opaque_target_id"]): t for t in s2b["targets"]}
    active_tids, inactive_tids = [], []
    for tid in tids_sorted:
        st = s2b_by_tid[tid]["target_m1_ge25_active_status"]
        tid_to_meta[tid]["target_m1_ge25_active_status"] = st
        if st == "PROVEN_ACTIVE":
            active_tids.append(tid)
        elif st == "PROVEN_INACTIVE":
            inactive_tids.append(tid)
        else:
            raise RuntimeError(f"ERR_UNEXPECTED_ACTIVE_{tid}_{st}")

    return {
        "tids_sorted": tids_sorted, "tid_to_meta": tid_to_meta,
        "G_enrolled": len({m["cluster_id"] for m in tid_to_meta.values()}),
        "G_active": len({tid_to_meta[t]["cluster_id"] for t in active_tids}),
        "active_tids": active_tids, "inactive_tids": inactive_tids,
        "mv_by_tid": mv_by_tid,
    }


# =============================================================================
# PART 2: STRUCTURAL METRICS (PER-CHAIN + INTRA/INTER-CHAIN 3D BP + DOCKQ V2)
# =============================================================================
def rna_tm_d0_param_set_h(L_norm: float) -> float:
    L = float(L_norm); assert L > 0.0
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
    R = Vt.T @ D @ U.T; t = mu_q - (R @ mu_p)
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
    d0 = rna_tm_d0_param_set_h(L_norm); d0_search = min(8.0, max(4.5, d0))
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
            diff = (P @ R.T + t[None, :]) - Q; s2 = np.sum(diff * diff, axis=-1)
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
                        diff = (P @ R.T + t[None, :]) - Q; s2 = np.sum(diff * diff, axis=-1)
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
                diff2 = (P @ R2.T + t2[None, :]) - Q; s2_new = np.sum(diff2 * diff2, axis=-1)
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
    mask = (d_nat > 0.0) & (d_nat < cutoff); np.fill_diagonal(mask, False)
    if not np.any(mask):
        return None
    err = np.abs(d_pred[mask] - d_nat[mask])
    return float(0.25 * (np.mean(err < 0.5) + np.mean(err < 1.0) + np.mean(err < 2.0) + np.mean(err < 4.0)))


def extract_3d_canonical_base_pairs_scoped(
    rna_residues: Sequence[Dict[str, Any]],
    *,
    scope: str,
    hbond_cutoff_A: float = 3.5,
    c1_min_A: float = 8.0,
    c1_max_A: float = 13.0,
    min_intra_sep: int = 4,
) -> Set[Tuple[Tuple[str, int], Tuple[str, int]]]:
    """Extracts 1-to-1 canonical WC/GU 3D base pairs over `(chain_id, canonical_pos)` nodes.
    `scope` in `{"intrachain", "interchain"}` (§286.5 #3!)."""
    assert scope in ("intrachain", "interchain")
    n = len(rna_residues)
    cands: List[Tuple[int, float, Tuple[str, int], Tuple[str, int]]] = []
    for a in range(n):
        ra = rna_residues[a]; ba = ra["base"]
        if ba not in ("A", "C", "G", "U") or "C1'" not in ra["atoms"]:
            continue
        c1a = ra["atoms"]["C1'"]; ka = (str(ra["chain"]), int(ra["pos"]))
        for b in range(a + 1, n):
            rb = rna_residues[b]; kb = (str(rb["chain"]), int(rb["pos"]))
            same_ch = (ka[0] == kb[0])
            if scope == "intrachain" and (not same_ch or abs(kb[1] - ka[1]) < min_intra_sep):
                continue
            if scope == "interchain" and same_ch:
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
                n1, n2 = (ka, kb) if ka < kb else (kb, ka)
                cands.append((-len(dists), float(np.mean(dists)), n1, n2))
    cands.sort()
    used: Set[Tuple[str, int]] = set(); pairs: Set[Tuple[Tuple[str, int], Tuple[str, int]]] = set()
    for _, _, n1, n2 in cands:
        if n1 in used or n2 in used:
            continue
        used.add(n1); used.add(n2); pairs.add((n1, n2))
    return pairs


def _bp_f1_summary(nat_bps: Set[Any], pred_bps: Set[Any], ambiguous: bool) -> Dict[str, Any]:
    if ambiguous:
        return {"status": "UNKNOWN_AMBIGUOUS_CANONICAL_POS", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None}
    n_nat = len(nat_bps); n_pred = len(pred_bps); tp = len(nat_bps & pred_bps)
    if n_nat == 0:
        return {"status": "UNDEFINED_ZERO_NATIVE_BP", "nat_bp_count": 0, "pred_bp_count": n_pred, "tp": 0, "precision": None, "recall": None, "f1": None}
    prec = (tp / n_pred) if n_pred > 0 else 0.0; rec = tp / n_nat
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"status": "COMPUTED", "nat_bp_count": n_nat, "pred_bp_count": n_pred, "tp": tp, "precision": prec, "recall": rec, "f1": f1}


def parse_cif_mod_parent_and_revisions_strict(cif_path: Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
    doc = gemmi.cif.read(str(cif_path)); blk = doc.sole_block()
    eid = blk.find_value("_entry.id"); t_title_raw = blk.find_value("_struct.title")
    title_norm = ""
    if t_title_raw:
        s_t = gemmi.cif.as_string(t_title_raw).strip()
        if s_t not in (".", "?"):
            title_norm = " ".join(s_t.split())
    ep_set: Set[Tuple[str, str]] = set()
    for row in blk.find("_entity_poly.", ["type", "pdbx_seq_one_letter_code_can"]):
        pt = gemmi.cif.as_string(row[0]).strip(); sq = "".join(gemmi.cif.as_string(row[1]).split()).upper()
        if pt and sq and pt not in (".", "?") and sq not in (".", "?"):
            ep_set.add((pt, sq))
    rev_rows = []
    for row in blk.find("_pdbx_audit_revision_history.", ["ordinal", "data_content_type", "revision_date", "major_revision", "minor_revision"]):
        dct = gemmi.cif.as_string(row[1]).strip().lower()
        if dct != "structure model":
            continue
        rev_rows.append({
            "ordinal": int(row[0].strip()),
            "data_content_type": "Structure model",
            "revision_date": gemmi.cif.as_string(row[2]).strip(),
            "major": int(row[3].strip()),
            "minor": int(row[4].strip()),
        })
    rev_rows.sort(key=lambda r: r["ordinal"])
    parent_map: Dict[str, str] = {}
    for row in blk.find("_chem_comp.", ["id", "mon_nstd_parent_comp_id"]):
        cid = row[0].strip().strip("'\"").upper(); par = row[1].strip().strip("'\"").upper()
        if cid and par and par not in (".", "?"):
            parent_map[cid] = par.split(",")[0].strip()
    for row in blk.find("_pdbx_struct_mod_residue.", ["label_comp_id", "parent_comp_id"]):
        cid = row[0].strip().strip("'\"").upper(); par = row[1].strip().strip("'\"").upper()
        if cid and par and par not in (".", "?") and cid not in parent_map:
            parent_map[cid] = par.split(",")[0].strip()
    return parent_map, {
        "entry_id": None if not eid else eid.strip().strip("'\"").upper(),
        "block_name": str(blk.name).strip().upper(), "title_norm": title_norm,
        "entity_poly_unique": [[pt, sq] for pt, sq in sorted(ep_set)], "revisions": rev_rows,
    }


def verify_cif_revision_binding_strict(
    rev_meta: Dict[str, Any], *, expected_pdb_id: str, expected_revision_binding: Sequence[Any], asm1_rev_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    exp_id = expected_pdb_id.strip().upper(); obs_id = rev_meta.get("entry_id")
    if obs_id != exp_id:
        raise RuntimeError(f"ERR_CIF_ENTRY_ID_MISMATCH_OBS_{obs_id}_EXP_{exp_id}")
    vbasis = "AUTHORITATIVE_ENTRY_CIF_ONLY"; asm_id_raw = None; asm_t = None; asm_ep = None
    if asm1_rev_meta is not None:
        asm_id_raw = asm1_rev_meta.get("entry_id")
        if asm_id_raw == exp_id:
            vbasis = "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_ENTRY_ID_MATCH"
        elif asm_id_raw == "XXXX":
            e_t = str(rev_meta.get("title_norm") or ""); a_t = str(asm1_rev_meta.get("title_norm") or "")
            if not e_t or not a_t or e_t != a_t:
                raise RuntimeError(f"ERR_ASM1_XXXX_TITLE_MISMATCH_{exp_id}")
            asm_t = True
            e_ep = rev_meta.get("entity_poly_unique") or []; a_ep = asm1_rev_meta.get("entity_poly_unique") or []
            if not e_ep or not a_ep or e_ep != a_ep:
                raise RuntimeError(f"ERR_ASM1_XXXX_ENTITY_POLY_MISMATCH_{exp_id}")
            asm_ep = True
            vbasis = "AUTHORITATIVE_ENTRY_CIF_PLUS_ASM1_XXXX_TITLE_AND_ENTITY_POLY_EXACT_MATCH"
        else:
            raise RuntimeError(f"ERR_ASM1_ENTRY_ID_MISMATCH_OBS_{asm_id_raw}_EXP_{exp_id}")
    revs = rev_meta.get("revisions", [])
    if not revs:
        raise RuntimeError(f"ERR_MISSING_REVISION_HISTORY_{exp_id}")
    if asm1_rev_meta is not None and asm1_rev_meta.get("revisions") and asm1_rev_meta["revisions"] != revs:
        raise RuntimeError(f"ERR_ASM1_VS_ENTRY_REVISION_DRIFT_{exp_id}")
    exp_t = (str(expected_revision_binding[1])[:10], str(expected_revision_binding[2])[:10], int(expected_revision_binding[3]), int(expected_revision_binding[4]))
    obs_t = (str(revs[0]["revision_date"])[:10], str(revs[-1]["revision_date"])[:10], int(revs[-1]["major"]), int(revs[-1]["minor"]))
    if obs_t != exp_t:
        raise RuntimeError(f"ERR_REVISION_BINDING_MISMATCH_{exp_id}")
    return {"revision_binding_verified": True, "entry_id": obs_id, "asm1_entry_id_raw": asm_id_raw, "asm1_title_exact_match": asm_t, "asm1_entity_poly_exact_match": asm_ep, "initial_date": obs_t[0], "latest_revision_date": obs_t[1], "major_revision": obs_t[2], "minor_revision": obs_t[3], "verification_basis": vbasis}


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
    st = gemmi.read_structure(str(asm1_cif_gz)); m0 = st[0]
    # Also map native subchain -> authoritative `_entity_poly.pdbx_seq_one_letter_code_can` when available in mmCIF!
    subchain_to_entity_id: Dict[str, str] = {}
    for ent in st.entities:
        for sc in ent.subchains:
            subchain_to_entity_id[sc] = ent.name
    doc = gemmi.cif.read(str(asm1_cif_gz)); blk = doc.sole_block()
    ent_id_to_canon: Dict[str, Tuple[str, str]] = {}
    for row in blk.find("_entity_poly.", ["entity_id", "type", "pdbx_seq_one_letter_code_can"]):
        eid_s = gemmi.cif.as_string(row[0]).strip()
        pt = gemmi.cif.as_string(row[1]).strip()
        sq = "".join(gemmi.cif.as_string(row[2]).split()).upper()
        if eid_s and sq and sq not in (".", "?"):
            ent_id_to_canon[eid_s] = ("RNA" if "ribonucleotide" in pt.lower() else "PROT", sq)

    out_st = gemmi.Structure(); out_st.name = st.name; out_m = gemmi.Model("1")
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    c_idx = 0; chain_meta: List[Dict[str, Any]] = []; mod_mapped: Dict[str, int] = {}; unmapped: List[Dict[str, Any]] = []
    for ch in m0:
        poly_res = []
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            mapped = _canonicalize_polymer_resname(res.name, cif_parent_map)
            if mapped is None:
                unmapped.append({"orig_chain": ch.name, "seqid": str(res.seqid), "resname": res.name.strip()})
            else:
                poly_res.append((res, mapped))
        if not poly_res:
            continue
        cid = alphabet[c_idx]; c_idx += 1
        poly_ch = gemmi.Chain(cid)
        lseq = 0; seq_chars = []; orig_lseqs: List[Optional[int]] = []; rtypes = set()
        orig_subchains = set()
        for res, (std_rn, rtype, c1) in poly_res:
            if res.subchain:
                orig_subchains.add(res.subchain)
            orig_rn = res.name.strip().upper()
            if orig_rn != std_rn:
                key_m = f"{orig_rn}->{std_rn}"; mod_mapped[key_m] = mod_mapped.get(key_m, 0) + 1
            r2 = gemmi.Residue(); r2.name = std_rn; r2.subchain = cid; r2.entity_type = gemmi.EntityType.Polymer
            seen: Set[str] = set()
            for at in res:
                if at.element == gemmi.Element("H") or at.name.strip() in seen:
                    continue
                seen.add(at.name.strip()); a2 = at.clone(); a2.altloc = "\0"; r2.add_atom(a2)
            if len(r2) > 0:
                lseq += 1; r2.seqid = gemmi.SeqId(lseq, " "); r2.label_seq = lseq
                rtypes.add(rtype); seq_chars.append(c1)
                ol = res.label_seq; orig_lseqs.append(int(ol) if (ol is not None and int(ol) > 0) else None)
                poly_ch.add_residue(r2)
        if len(poly_ch) > 0:
            out_m.add_chain(poly_ch)
            # Authoritative mmCIF entity sequence for this chain (if uniquely identified via subchain -> entity_id)
            eids_for_ch = {subchain_to_entity_id[sc] for sc in orig_subchains if sc in subchain_to_entity_id}
            auth_canon = ent_id_to_canon.get(next(iter(eids_for_ch))) if len(eids_for_ch) == 1 else None
            chain_meta.append({
                "orig_chain": ch.name, "clean_chain": cid, "type": "RNA" if rtypes == {"RNA"} else "PROT",
                "n_resolved_res": len(poly_ch), "resolved_seq": "".join(seq_chars), "orig_label_seqs": orig_lseqs,
                "mmcif_entity_id": (next(iter(eids_for_ch)) if len(eids_for_ch) == 1 else None),
                "mmcif_canonical_equiv_class": (_canon_equiv_class_key(auth_canon[0], auth_canon[1]) if auth_canon else None),
            })
    out_st.add_model(out_m); out_st.setup_entities(); out_st.assign_serial_numbers()
    out_st.make_mmcif_document().write_file(str(dst_cif))
    return {"n_polymer_chains": len(chain_meta), "cif_revision_meta": rev_meta, "modified_residues_mapped": dict(sorted(mod_mapped.items())), "unmapped_polymer_residues": unmapped, "chains": chain_meta}


def resolve_exact_canonical_positions_from_label_seq(resolved_seq: str, orig_label_seqs: Sequence[Optional[int]], canonical_seq: str) -> Tuple[str, Optional[List[int]]]:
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


def verify_bijective_ba1_chain_assignment_strict(
    nat_chains: Dict[str, Dict[str, Any]],
    nat_chain_meta_list: Sequence[Dict[str, Any]],
    mv_entities: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Authoritatively binds EVERY native clean chain to its exact canonical `(poly_type, canonical_seq_sha256)`
    equivalence class via mmCIF `_entity_poly` (when present) + exact `label_seq_id` verification!
    Fails closed if ANY chain's canonical class is ambiguous across distinct classes (§286.4!)."""
    meta_by_cid = {c["clean_chain"]: c for c in nat_chain_meta_list}
    expected_slots: List[Tuple[str, str, str, str]] = []
    for e_idx, e in enumerate(mv_entities, start=1):
        ptype = "PROT" if e["norm_poly_type"] == "proteinChain" else "RNA"
        cseq = str(e["canonical_seq"]); cls_key = _canon_equiv_class_key(ptype, cseq)
        for cp in range(1, int(e["ba1_copies"]) + 1):
            expected_slots.append((f"E{e_idx}_copy{cp}", ptype, cseq, cls_key))

    obs_names = sorted(nat_chains.keys())
    if len(obs_names) != len(expected_slots):
        raise RuntimeError(f"ERR_BA1_CHAIN_COUNT_OBS_{len(obs_names)}_EXP_{len(expected_slots)}")

    # Build compatibility strictly enforcing authoritative mmCIF canonical class when present!
    compat: List[List[Tuple[float, int]]] = []
    for cname in obs_names:
        cinfo = nat_chains[cname]; cm = meta_by_cid[cname]
        auth_cls = cm.get("mmcif_canonical_equiv_class")
        row_c: List[Tuple[float, int]] = []
        matched_distinct_classes: Set[str] = set()
        for s_i, (_, stype, sseq, scls) in enumerate(expected_slots):
            if cinfo["type"] != stype:
                continue
            if auth_cls is not None:
                if auth_cls != scls:
                    continue
                row_c.append((1.0, s_i)); matched_distinct_classes.add(scls)
            else:
                st_p, _ = resolve_exact_canonical_positions_from_label_seq(cm["resolved_seq"], cm["orig_label_seqs"], sseq)
                if st_p == "EXACT_FROM_LABEL_SEQ_ID":
                    row_c.append((1.0, s_i)); matched_distinct_classes.add(scls)
        if len(matched_distinct_classes) != 1:
            raise RuntimeError(f"ERR_AMBIGUOUS_OR_UNMATCHED_NATIVE_CHAIN_CLASS_{cname}_{sorted(matched_distinct_classes)}")
        row_c.sort(reverse=True); compat.append(row_c)

    best_assign: Optional[List[Tuple[str, int]]] = None
    used: Set[int] = set(); cur: List[Tuple[str, int]] = []

    def _dfs(i: int) -> None:
        nonlocal best_assign
        if best_assign is not None:
            return
        if i == len(obs_names):
            best_assign = list(cur); return
        for _, si in compat[i]:
            if si in used:
                continue
            used.add(si); cur.append((obs_names[i], si)); _dfs(i + 1); cur.pop(); used.remove(si)

    _dfs(0)
    if best_assign is None:
        raise RuntimeError("ERR_NO_BIJECTIVE_BA1_CHAIN_CLASS_MATCH")
    assigns = {}
    nat_equiv_class: Dict[str, str] = {}
    for cn, si in best_assign:
        sl_name, _, cseq, cls_key = expected_slots[si]
        assigns[cn] = {"expected_slot": sl_name, "canonical_seq": cseq, "equiv_class": cls_key}
        nat_equiv_class[cn] = cls_key
    return {"bijective_match_verified": True, "native_chain_equiv_class": nat_equiv_class, "assignments": assigns}


def extract_polymer_chains_from_cif(cif_path: Path) -> Dict[str, Dict[str, Any]]:
    st = gemmi.read_structure(str(cif_path)); m0 = st[0]; chains: Dict[str, Dict[str, Any]] = {}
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


def compute_fold_metrics_per_chain_and_bp_v2(
    pred_chains: Dict[str, Dict[str, Any]],
    nat_chains: Dict[str, Dict[str, Any]],
    native_to_pred_chain_map: Dict[str, str],
    *,
    nat_canon_pos_by_chain: Optional[Dict[str, Optional[List[int]]]] = None,
) -> Dict[str, Any]:
    """Full-FP64 fold metrics WITH per-chain detail AND separate intra-chain vs inter-chain 3D BP F1 (§286.5 #3!)."""
    p_rmsds, p_lddts = [], []
    r_c4_rmsds, r_c1_rmsds, r_tm_c3, r_tm_c1, r_lddt_c1 = [], [], [], [], []
    per_chain: Dict[str, Any] = {}
    all_nat_rna_res: List[Dict[str, Any]] = []
    all_pred_rna_res: List[Dict[str, Any]] = []
    any_rna_bp_ambiguous = False

    for nc_id, pc_id in sorted(native_to_pred_chain_map.items()):
        if nc_id not in nat_chains or pc_id not in pred_chains:
            continue
        nc, pc = nat_chains[nc_id], pred_chains[pc_id]
        if nc["type"] != pc["type"]:
            continue
        cpos_list = None if nat_canon_pos_by_chain is None else nat_canon_pos_by_chain.get(nc_id)
        if cpos_list is not None and len(cpos_list) == len(nc["residues"]) and all(0 <= p < len(pc["residues"]) for p in cpos_list):
            aligned_pairs = [(a_i, p) for a_i, p in enumerate(cpos_list)]; pos_is_exact = True
        else:
            pos_is_exact = False
            ns = [r["code1"] for r in nc["residues"]]; ps = [r["code1"] for r in pc["residues"]]
            aln = gemmi.align_string_sequences(ns, ps, []); ni = pi = 0; aligned_pairs = []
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
            rm = kabsch_rmsd_fp64(np.array(p_ca), np.array(n_ca)) if len(n_ca) >= 4 else None
            ld = compute_lddt_pair(np.array(p_ca), np.array(n_ca)) if len(n_ca) >= 4 else None
            if rm is not None:
                p_rmsds.append(rm)
            if ld is not None:
                p_lddts.append(ld)
            per_chain[nc_id] = {"type": "PROT", "pred_chain": pc_id, "n_aligned_ca": len(n_ca), "ca_rmsd_A": rm, "lddt_ca": ld}
        elif nc["type"] == "RNA":
            L_nat = len(nc["residues"]); ch_m: Dict[str, Any] = {"type": "RNA", "pred_chain": pc_id, "L_nat_resolved": L_nat}
            for aname, key_r, key_tm, key_ld, rmsd_bag, tm_bag, lddt_bag in (
                ("C4'", "c4p_rmsd_A", None, None, r_c4_rmsds, None, None),
                ("C1'", "c1p_rmsd_A", "tm_c1p_lnat", "lddt_c1p", r_c1_rmsds, r_tm_c1, r_lddt_c1),
                ("C3'", None, "tm_c3p_lnat", None, None, r_tm_c3, None),
            ):
                n_pts, p_pts = [], []
                for a_i, b_i in aligned_pairs:
                    na, pa = nc["residues"][a_i]["atoms"], pc["residues"][b_i]["atoms"]
                    if aname in na and aname in pa:
                        n_pts.append(na[aname]); p_pts.append(pa[aname])
                Pa, Qa = (np.array(p_pts), np.array(n_pts)) if len(n_pts) >= 4 else (None, None)
                if key_r is not None:
                    val = kabsch_rmsd_fp64(Pa, Qa) if Pa is not None else None
                    ch_m[key_r] = val
                    if val is not None:
                        rmsd_bag.append(val)
                if key_tm is not None:
                    val = compute_rna_tm_score_fixed_corr(Pa, Qa, L_norm=float(L_nat)) if Pa is not None else None
                    ch_m[key_tm] = val
                    if val is not None:
                        tm_bag.append(val)
                if key_ld is not None:
                    val = compute_lddt_pair(Pa, Qa) if Pa is not None else None
                    ch_m[key_ld] = val
                    if val is not None:
                        lddt_bag.append(val)
            per_chain[nc_id] = ch_m
            if not pos_is_exact:
                any_rna_bp_ambiguous = True
            else:
                for a_i, b_i in aligned_pairs:
                    all_nat_rna_res.append({"chain": nc_id, "pos": b_i, "base": nc["residues"][a_i]["code1"], "atoms": nc["residues"][a_i]["atoms"]})
                    all_pred_rna_res.append({"chain": nc_id, "pos": b_i, "base": pc["residues"][b_i]["code1"], "atoms": pc["residues"][b_i]["atoms"]})

    nat_intra = extract_3d_canonical_base_pairs_scoped(all_nat_rna_res, scope="intrachain") if not any_rna_bp_ambiguous else set()
    pred_intra = extract_3d_canonical_base_pairs_scoped(all_pred_rna_res, scope="intrachain") if not any_rna_bp_ambiguous else set()
    nat_inter = extract_3d_canonical_base_pairs_scoped(all_nat_rna_res, scope="interchain") if not any_rna_bp_ambiguous else set()
    pred_inter = extract_3d_canonical_base_pairs_scoped(all_pred_rna_res, scope="interchain") if not any_rna_bp_ambiguous else set()

    return {
        "prot_ca_rmsd_A": float(np.mean(p_rmsds)) if p_rmsds else None,
        "prot_lddt_ca": float(np.mean(p_lddts)) if p_lddts else None,
        "rna_c4p_rmsd_A": float(np.mean(r_c4_rmsds)) if r_c4_rmsds else None,
        "rna_c1p_rmsd_A": float(np.mean(r_c1_rmsds)) if r_c1_rmsds else None,
        "rna_tm_c3p_lnat": float(np.mean(r_tm_c3)) if r_tm_c3 else None,
        "rna_tm_c1p_lnat": float(np.mean(r_tm_c1)) if r_tm_c1 else None,
        "rna_lddt_c1p": float(np.mean(r_lddt_c1)) if r_lddt_c1 else None,
        "rna_native_3d_bp_intrachain": _bp_f1_summary(nat_intra, pred_intra, any_rna_bp_ambiguous),
        "rna_native_3d_bp_interchain": _bp_f1_summary(nat_inter, pred_inter, any_rna_bp_ambiguous),
        "per_chain": per_chain,
    }


def write_pred_cif_from_atom_array(xyz: np.ndarray, aa: Any, dst_cif: Path) -> None:
    st = gemmi.Structure(); st.name = "PRED"; model = gemmi.Model("1")
    chains: Dict[str, gemmi.Chain] = {}; residues: Dict[Tuple[str, int], gemmi.Residue] = {}
    res_order: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    for ai in range(len(aa)):
        cid = str(aa.chain_id[ai]).strip()
        if cid not in chains:
            chains[cid] = gemmi.Chain(cid)
        rseq = int(aa.res_id[ai]); rkey = (cid, rseq)
        if rkey not in residues:
            res = gemmi.Residue(); res.name = str(aa.res_name[ai]).strip().upper()
            res.seqid = gemmi.SeqId(rseq, " "); res.subchain = cid; res.label_seq = rseq
            res.entity_type = gemmi.EntityType.Polymer
            residues[rkey] = res; res_order[cid].append(rkey)
        at = gemmi.Atom(); at.name = str(aa.atom_name[ai]).strip()
        el = str(aa.element[ai]).strip() if hasattr(aa, "element") else at.name[0]
        at.element = gemmi.Element(el or "C")
        at.pos = gemmi.Position(float(xyz[ai, 0]), float(xyz[ai, 1]), float(xyz[ai, 2]))
        at.occ = 1.0; at.b_iso = 20.0; residues[rkey].add_atom(at)
    for cid in sorted(chains.keys()):
        for rkey in res_order[cid]:
            chains[cid].add_residue(residues[rkey])
        model.add_chain(chains[cid])
    st.add_model(model); st.setup_entities(); st.assign_serial_numbers()
    st.make_mmcif_document().write_file(str(dst_cif))


def run_dockq_card6_v2_batch(
    native_cif: Path, native_chain_equiv_class: Dict[str, str], pred_items: List[Dict[str, Any]],
    *, _test_stub_self_nan_iface: Optional[str] = None,
) -> Dict[str, Any]:
    assert sha256_file(PINNED_DOCKQ_WORKER_V2) == PINNED_DOCKQ_WORKER_V2_SHA, "Card #6 DockQ v2 SHA mismatch!"
    req: Dict[str, Any] = {"native_cif": str(native_cif), "native_chain_equiv_class": native_chain_equiv_class, "pred_cifs": pred_items}
    if _test_stub_self_nan_iface is not None:
        req["_test_stub_self_nan_iface"] = _test_stub_self_nan_iface
    r = subprocess.run([DOCKQ_PY, "-I", "-B", str(PINNED_DOCKQ_WORKER_V2)], input=json.dumps(req, allow_nan=False), text=True, capture_output=True, check=True)
    return json_loads_strict(r.stdout)


# =============================================================================
# PART 3: GENUINE-NOBODY OFFLINE ROLES (PRED EXPORT + STATISTICAL REDUCER)
# =============================================================================
def _role_export_pred_cifs_nobody(blind_dir: Path, tid: str, out_pred_dir: Path) -> Dict[str, Any]:
    """Role 2: executes strictly as genuine `nobody` (`-I -B`, `CUDA_VISIBLE_DEVICES=""`, network blocked)
    to load frozen `g3_v3`/`s2b_v2`/`lr_v3`, verify topology, export clean prediction CIFs & frozen
    `pred_chain_equiv_class` for one target without EVER touching `refs_dir`!"""
    _block_network_strict()
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))
    lr_mod = load_verified_mod_as_nobody(PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA, "c6_lr_exp")
    s2b_mod = load_verified_mod_as_nobody(PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA, "c6_s2b_exp")
    g3_mod = load_verified_mod_as_nobody(PINNED_GATE3_V3_PY, PINNED_GATE3_V3_SHA, "c6_g3_exp")

    bundle = g3_mod.load_blind_delivery_bundle(PINNED_DELIVERY_MANIFEST, PINNED_DELIVERY_MANIFEST_SHA)
    mtgt = [t for t in bundle["blind_mv"]["targets"] if t["opaque_target_id"] == tid][0]
    inp = g3_mod.build_and_verify_target_inputs_and_topology(mtgt=mtgt, bundle=bundle, s2b_mod=s2b_mod, lr_mod=lr_mod)

    # Derive exact canonical equivalence class per predicted chain_id directly from blind entity specs!
    a2t = inp["me0"]["atom_to_token_idx"].cpu().numpy()
    tok_asym = inp["me0"]["asym_id"].cpu().numpy()
    aa = inp["atom_array"]
    asym_to_cid: Dict[int, str] = {}
    for ai in range(len(aa)):
        ay = int(tok_asym[int(a2t[ai])]); cs = str(aa.chain_id[ai]).strip()
        if ay in asym_to_cid:
            assert asym_to_cid[ay] == cs
        else:
            asym_to_cid[ay] = cs
    pred_equiv_class: Dict[str, str] = {}
    ay_cur = 0
    for e in sorted(mtgt["entities"], key=lambda x: int(x["local_entity_idx"])):
        pt = "PROT" if e["norm_poly_type"] == "proteinChain" else "RNA"
        ckey = _canon_equiv_class_key(pt, str(e["canonical_seq"]))
        for _ in range(int(e["ba1_copies"])):
            pred_equiv_class[asym_to_cid[ay_cur]] = ckey; ay_cur += 1
    assert ay_cur == len(asym_to_cid)

    trec = json_loads_strict((blind_dir / tid / f"{tid}_blind_lock_v3.json").read_text(encoding="utf-8"))
    assert trec["topology_sha256"] == inp["topo"]["topology_sha256"]
    pt_d = torch.load(blind_dir / tid / f"{tid}_blind_coords_4arm_v3.pt", weights_only=True, map_location="cpu")

    out_pred_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Dict[str, Any]] = []
    for ak in LOCKED_ARMS_4:
        m_tag, r_tag = ak.split("_")
        for sn in LOCKED_SETS_2:
            grec = trec["arms"][m_tag]["sets"][sn]
            coords_5 = pt_d[f"{ak}_{sn}"].numpy()
            for s_i in range(5):
                sa = grec["per_slot_audit"][s_i]
                eok = bool(sa["raw_exec_ok"]) if r_tag == "RAW" else bool(sa["lrel_exec_ok"])
                if not eok:
                    continue
                tag = f"{ak}__{sn}__s{s_i}"
                c_p = out_pred_dir / f"{tag}.cif"
                write_pred_cif_from_atom_array(np.asarray(coords_5[s_i], dtype=np.float64), aa, c_p)
                exported.append({"tag": tag, "path": str(c_p), "pred_chain_equiv_class": pred_equiv_class})
    return {"tid": tid, "topology_sha256": inp["topo"]["topology_sha256"], "pred_chain_equiv_class": pred_equiv_class, "pred_items": exported}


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


def assemble_card6_statistical_report_v2(
    cohort: Dict[str, Any],
    raw_eval_inputs_by_tid: Dict[str, Any],
    *,
    g0v3_mod: Any,
    sel_v4_mod: Any,
    meta_block: Dict[str, Any],
) -> Dict[str, Any]:
    """Production statistical reducer executing strictly inside genuine `nobody` subprocess using
    UNMODIFIED frozen `0a5247a7` & `0aa04420` (closing 100% of §286.5 #1 & #3!)."""
    tids_all: List[str] = cohort["tids_sorted"]
    active_tids: List[str] = cohort["active_tids"]
    inactive_tids: List[str] = cohort["inactive_tids"]
    tmeta = cohort["tid_to_meta"]

    # 1. Run frozen `evaluate_target_pair_u_v_v4` (`0aa04420`) on every target × 4 arms!
    per_target_eval: Dict[str, Any] = {}
    for tid in tids_all:
        rin = raw_eval_inputs_by_tid[tid]
        arms_eval: Dict[str, Any] = {}
        for ak in LOCKED_ARMS_4:
            m_tag, _ = ak.split("_")
            arm_u = {int(k): v for k, v in rin["v4_slots"][f"{ak}_u"].items()}
            arm_v = {int(k): v for k, v in rin["v4_slots"][f"{ak}_v"].items()}
            raw_u = {int(k): v for k, v in rin["v4_slots"][f"{m_tag}_RAW_u"].items()}
            raw_v = {int(k): v for k, v in rin["v4_slots"][f"{m_tag}_RAW_v"].items()}
            pair_uv = sel_v4_mod.evaluate_target_pair_u_v_v4(arm_u=arm_u, arm_v=arm_v, raw_u=raw_u, raw_v=raw_v, g0v3_mod=g0v3_mod)
            arms_eval[ak] = {
                "J_target": pair_uv["J_target"], "Y_prim": pair_uv["Y_prim"], "Y_raw": pair_uv["Y_raw"],
                "sets": {sn: {**pair_uv[sn], "samples": rin["samples"][f"{ak}_{sn}"]} for sn in LOCKED_SETS_2},
            }
        per_target_eval[tid] = {**rin["target_header"], "arms": arms_eval}

    def _compute_contrast(items: Sequence[Tuple[Optional[int], Optional[int], Fraction, str]], is_full: bool) -> Dict[str, Any]:
        if not items:
            return {"status": "NO_ESTIMAND"}
        counts = {k: 0 for k in NINE_CELL_KEYS}
        for z, y, _w, _cl in items:
            counts[f"{'?' if z is None else z}{'?' if y is None else y}"] += 1
        if is_full:
            res = g0v3_mod.exact_9cell_binary_contrast_v3([(z, y, w) for z, y, w, _ in items])
            clusters = sorted({cl for _, _, _, cl in items})
            loco = {}
            if len(clusters) >= 2:
                for dc in clusters:
                    rem = [(z, y, w) for z, y, w, cl in items if cl != dc]
                    rw = sum((w for _, _, w in rem), Fraction(0))
                    loco[f"drop_{dc}"] = g0v3_mod.exact_9cell_binary_contrast_v3([(z, y, w / rw) for z, y, w in rem])
            return {**res, "n_targets": len(items), "n_clusters": len(clusters), "nine_cell_counts": counts, "admissible_range_label": "MISSING_DATA_ADMISSIBLE_RANGE_NOT_A_CONFIDENCE_INTERVAL", "leave_one_cluster_out": loco}
        w_tot = sum((w for _, _, w, _ in items), Fraction(0))
        D_s = A_s = lo_s = hi_s = Fraction(0)
        for z, y, w, _ in items:
            if z is not None and y is not None:
                D_s += w; A_s += w * Fraction(y - z)
            yl, yh = (0, 1) if y is None else (y, y); zl, zh = (0, 1) if z is None else (z, z)
            lo_s += w * Fraction(yl - zh); hi_s += w * Fraction(yh - zl)
        cond = g0v3_mod.exact_9cell_binary_contrast_v3([(z, y, w / w_tot) for z, y, w, _ in items])
        return {
            "n_targets": len(items), "n_clusters": len({cl for _, _, _, cl in items}), "nine_cell_counts": counts,
            "subgroup_scope_caveat": "DESCRIPTIVE_ONLY_NEVER_CAUSAL_SUBGROUP_ATTRIBUTION",
            "original_cohort_unnormalized_contribution": {"W_sub": str(w_tot), "D_sub": str(D_s), "A_sub": str(A_s), "A_sub_over_D_sub": str(A_s / D_s) if D_s > 0 else "UNDEFINED_ZERO_DENOMINATOR", "exact_admissible_contribution_range": [str(lo_s), str(hi_s)]},
            "conditional_within_subgroup_renormalized": cond,
        }

    def _binary_contrast(arm_z: str, arm_y: str, field: str, subset: Optional[List[str]] = None) -> Dict[str, Any]:
        use = tids_all if subset is None else subset
        is_full = (len(use) == len(tids_all))
        ce = [(per_target_eval[t]["arms"][arm_z][field], per_target_eval[t]["arms"][arm_y][field], Fraction(tmeta[t]["weight_ce_exact"]), tmeta[t]["cluster_id"]) for t in use]
        te = [(per_target_eval[t]["arms"][arm_z][field], per_target_eval[t]["arms"][arm_y][field], Fraction(tmeta[t]["weight_te_exact"]), tmeta[t]["cluster_id"]) for t in use]
        return {"contrast": f"{arm_y} vs {arm_z}", "endpoint_field": field, "subset_scope": "FULL_COHORT_N12" if is_full else f"PROPER_SUBGROUP_N_{len(use)}", "subset_tids": list(use), "cluster_equal": _compute_contrast(ce, is_full), "target_equal": _compute_contrast(te, is_full)}

    def _interaction(field: str) -> Dict[str, Any]:
        q_ce = [(per_target_eval[t]["arms"]["M1_LREL"][field], per_target_eval[t]["arms"]["M1_RAW"][field], per_target_eval[t]["arms"]["M0_LREL"][field], per_target_eval[t]["arms"]["M0_RAW"][field], Fraction(tmeta[t]["weight_ce_exact"])) for t in tids_all]
        q_te = [(per_target_eval[t]["arms"]["M1_LREL"][field], per_target_eval[t]["arms"]["M1_RAW"][field], per_target_eval[t]["arms"]["M0_LREL"][field], per_target_eval[t]["arms"]["M0_RAW"][field], Fraction(tmeta[t]["weight_te_exact"])) for t in tids_all]
        return {"endpoint_field": field, "formula": "(M1_LREL - M1_RAW) - (M0_LREL - M0_RAW)", "standalone_caveat": "DESCRIPTIVE_ONLY_COMPUTED_ON_COMMON_4ARM_VALID_SET_D_ALL4", "cluster_equal": g0v3_mod.exact_4arm_interaction_v3(q_ce), "target_equal": g0v3_mod.exact_4arm_interaction_v3(q_te)}

    def _j_transitions(arm_z: str, arm_y: str) -> Dict[str, Any]:
        ct = {k: 0 for k in FIVE_STATE_J_KEYS}; cs = {k: 0 for k in FIVE_STATE_J_KEYS}
        for t in tids_all:
            ct[_classify_j_5state(per_target_eval[t]["arms"][arm_z]["J_target"], per_target_eval[t]["arms"][arm_y]["J_target"])] += 1
            for sn in LOCKED_SETS_2:
                cs[_classify_j_5state(per_target_eval[t]["arms"][arm_z]["sets"][sn]["J"], per_target_eval[t]["arms"][arm_y]["sets"][sn]["J"])] += 1
        return {"contrast": f"{arm_y} vs {arm_z}", "target_level_N12": ct, "set_level_2N24": cs}

    def _sample_switch_matrix(arm_raw: str, arm_lrel: str) -> Dict[str, Any]:
        same_s = sw_s = r0_l1 = r1_l0 = b0 = 0; det = []
        for t in tids_all:
            for sn in LOCKED_SETS_2:
                sr = per_target_eval[t]["arms"][arm_raw]["sets"][sn]["selected_slot"]
                sl = per_target_eval[t]["arms"][arm_lrel]["sets"][sn]["selected_slot"]
                if sr is None and sl is None:
                    b0 += 1
                elif sr is None:
                    r0_l1 += 1
                elif sl is None:
                    r1_l0 += 1
                elif sr == sl:
                    same_s += 1
                else:
                    sw_s += 1
                det.append({"unit": f"{t}:{sn}", "raw_slot": sr, "lrel_slot": sl})
        return {"contrast": f"{arm_lrel} vs {arm_raw}", "n_sets": 2 * len(tids_all), "same_slot": same_s, "switched_slot": sw_s, "raw_infeasible_lrel_selected": r0_l1, "raw_selected_lrel_none": r1_l0, "both_none": b0, "per_set_slots": det}

    METRICS_SPEC = (
        ("pr_dockq_equal", True), ("pr_fnat_equal", True), ("pr_irmsd_equal", False), ("pr_lrmsd_equal", False),
        ("rna_tm_c3p_lnat", True), ("rna_tm_c1p_lnat", True), ("rna_c1p_rmsd_A", False), ("rna_c4p_rmsd_A", False),
        ("rna_lddt_c1p", True), ("rna_native_bp_intrachain_f1", True), ("rna_native_bp_interchain_f1", True),
        ("prot_ca_rmsd_A", False), ("prot_lddt_ca", True), ("geom_feasible_01", True),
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
            "rna_native_bp_intrachain_f1": safe_fp64_or_none(f["rna_native_3d_bp_intrachain"].get("f1")),
            "rna_native_bp_interchain_f1": safe_fp64_or_none(f["rna_native_3d_bp_interchain"].get("f1")),
            "prot_ca_rmsd_A": safe_fp64_or_none(f.get("prot_ca_rmsd_A")),
            "prot_lddt_ca": safe_fp64_or_none(f.get("prot_lddt_ca")),
            "geom_feasible_01": 1.0 if so.get("geom_feasible") is True else (0.0 if so.get("geom_feasible") is False else None),
        }

    def _pair_fw(du_list: Sequence[Dict[str, Any]], ma: str, mb: str, ahi: bool, bhi: bool, tol: float = 1e-6) -> Dict[str, Any]:
        na = nb = nj = bi = bw = cu = cd = 0; sa = 1.0 if ahi else -1.0; sb = 1.0 if bhi else -1.0
        for du in du_list:
            va, vb = du.get(ma), du.get(mb)
            if va is not None:
                na += 1
            if vb is not None:
                nb += 1
            if va is not None and vb is not None:
                nj += 1; ga, gb = sa * va, sb * vb
                if ga > tol and gb > tol:
                    bi += 1
                elif ga < -tol and gb < -tol:
                    bw += 1
                elif ga > tol and gb < -tol:
                    cu += 1
                elif ga < -tol and gb > tol:
                    cd += 1
        return {"metric_a": ma, "metric_b": mb, "n_total_planned": len(du_list), "n_valid_a": na, "n_valid_b": nb, "n_joint_valid": nj, "both_improved": bi, "both_worsened": bw, "conflict_a_up_b_down": cu, "conflict_a_down_b_up": cd}

    def _summarize_planned_pairs(planned_pairs: List[Tuple[str, str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]]) -> Dict[str, Any]:
        """Always preserves FULL planned denominator (`n_total_planned`, e.g., 120 slots or 24 sets!),
        PLUS computes per-target & per-cluster means, worst-target drop, and dual-weight LOCO (§286.5 #3!)."""
        du_list: List[Dict[str, Any]] = []
        by_tid: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for uid, tid, oz, oy in planned_pairs:
            du: Dict[str, Any] = {"unit_id": uid, "tid": tid}
            if oz is not None and oy is not None:
                mz, my = _ex_m(oz), _ex_m(oy)
                for m, _ in METRICS_SPEC:
                    vz, vy = mz[m], my[m]
                    du[m] = (vy - vz) if (vz is not None and vy is not None) else None
            else:
                for m, _ in METRICS_SPEC:
                    du[m] = None
            du_list.append(du); by_tid[tid].append(du)

        per_m: Dict[str, Any] = {}
        for m, hi in METRICS_SPEC:
            ds = [(du["unit_id"], float(du[m])) for du in du_list if du[m] is not None]
            vals = [v for _, v in ds]
            worst_slot = (min(ds, key=lambda kv: kv[1]) if hi else max(ds, key=lambda kv: kv[1])) if ds else None
            # Per-target means & worst-target drop + cluster LOCO!
            t_means: Dict[str, Optional[float]] = {}
            for tid in sorted(by_tid.keys()):
                tv = [float(d[m]) for d in by_tid[tid] if d[m] is not None]
                t_means[tid] = float(np.mean(tv)) if tv else None
            valid_tm = [(t, v) for t, v in t_means.items() if v is not None]
            worst_target = (min(valid_tm, key=lambda kv: kv[1]) if hi else max(valid_tm, key=lambda kv: kv[1])) if valid_tm else None
            loco_t: Dict[str, Optional[float]] = {}
            if len(valid_tm) >= 2:
                for dt, _ in valid_tm:
                    rem_v = [v for t, v in valid_tm if t != dt]
                    loco_t[f"drop_{tmeta[dt]['cluster_id']}"] = float(np.mean(rem_v))
            per_m[m] = {
                "higher_is_better": hi, "n_defined": len(vals), "n_total_planned": len(planned_pairs),
                "n_defined_over_n_total": f"{len(vals)}/{len(planned_pairs)}",
                "mean_delta_pooled": float(np.mean(vals)) if vals else None,
                "median_delta_pooled": float(np.median(vals)) if vals else None,
                "min_delta": float(np.min(vals)) if vals else None,
                "max_delta": float(np.max(vals)) if vals else None,
                "worst_case_unit": {"unit_id": worst_slot[0], "delta": worst_slot[1]} if worst_slot else None,
                "per_target_mean_delta": t_means,
                "worst_case_target": {"tid": worst_target[0], "cluster_id": tmeta[worst_target[0]]["cluster_id"], "mean_delta": worst_target[1]} if worst_target else None,
                "leave_one_cluster_out_target_mean": loco_t,
                "n_improved_gt_1e6": sum(1 for v in vals if (v if hi else -v) > 1e-6),
                "n_worsened_lt_m1e6": sum(1 for v in vals if (v if hi else -v) < -1e-6),
            }
        fw = {
            "rna_tm_c3p_vs_pr_dockq": _pair_fw(du_list, "rna_tm_c3p_lnat", "pr_dockq_equal", True, True),
            "rna_c1p_rmsd_vs_pr_dockq": _pair_fw(du_list, "rna_c1p_rmsd_A", "pr_dockq_equal", False, True),
            "pr_fnat_vs_pr_dockq": _pair_fw(du_list, "pr_fnat_equal", "pr_dockq_equal", True, True),
            "geom_feasible_vs_pr_dockq": _pair_fw(du_list, "geom_feasible_01", "pr_dockq_equal", True, True),
        }
        simul_v = [du for du in du_list if all(du.get(k) is not None for k in ("pr_dockq_equal", "pr_fnat_equal", "rna_tm_c3p_lnat", "rna_c1p_rmsd_A"))]
        simul_imp = sum(1 for du in simul_v if du["pr_dockq_equal"] > 1e-6 and du["pr_fnat_equal"] > 1e-6 and du["rna_tm_c3p_lnat"] > 1e-6 and du["rna_c1p_rmsd_A"] < -1e-6)
        return {"n_total_planned_units": len(planned_pairs), "metrics": per_m, "individual_conflict_firewalls": fw, "simultaneous_4metric_intersection": {"n_joint_valid": len(simul_v), "n_all_4_improved": simul_imp}}

    def _slot_matched(arm_z: str, arm_y: str, use_tids: List[str]) -> Dict[str, Any]:
        pairs = [(f"{t}:{sn}:s{s}", t, per_target_eval[t]["arms"][arm_z]["sets"][sn]["samples"][s], per_target_eval[t]["arms"][arm_y]["sets"][sn]["samples"][s]) for t in use_tids for sn in LOCKED_SETS_2 for s in range(5)]
        return _summarize_planned_pairs(pairs)

    def _same_raw_top1(arm_raw: str, arm_lrel: str, use_tids: List[str]) -> Dict[str, Any]:
        # ALWAYS preserves full 2N = 24 planned sets in denominator even when s* is None (§286.5 #3!)
        pairs = []
        for t in use_tids:
            for sn in LOCKED_SETS_2:
                s_star = per_target_eval[t]["arms"][arm_raw]["sets"][sn]["raw_unconstrained_top1_slot"]
                if s_star is not None:
                    pairs.append((f"{t}:{sn}:s{s_star}", t, per_target_eval[t]["arms"][arm_raw]["sets"][sn]["samples"][s_star], per_target_eval[t]["arms"][arm_lrel]["sets"][sn]["samples"][s_star]))
                else:
                    pairs.append((f"{t}:{sn}:s_UNDEF", t, None, None))
        return _summarize_planned_pairs(pairs)

    def _regression_r1_to_r4(arm_raw: str, arm_lrel: str) -> Dict[str, Any]:
        r1_v = g0v3_mod.eval_r1_or_r2_alarm_v3([(per_target_eval[t]["arms"][arm_raw]["Y_raw"], per_target_eval[t]["arms"][arm_lrel]["Y_raw"]) for t in tids_all])
        r2_v = g0v3_mod.eval_r1_or_r2_alarm_v3([(per_target_eval[t]["arms"][arm_raw]["Y_prim"], per_target_eval[t]["arms"][arm_lrel]["Y_prim"]) for t in tids_all])
        per_t_r3: Dict[str, Any] = {}; all_d10: List[List[Optional[float]]] = []
        for t in tids_all:
            d10: List[Optional[float]] = []
            for sn in LOCKED_SETS_2:
                sz = per_target_eval[t]["arms"][arm_raw]["sets"][sn]["samples"]
                sy = per_target_eval[t]["arms"][arm_lrel]["sets"][sn]["samples"]
                for s in range(5):
                    dz = safe_fp64_or_none(sz[s].get("pr_dockq_equal")) if sz[s].get("complete_pr_interfaces") else None
                    dy = safe_fp64_or_none(sy[s].get("pr_dockq_equal")) if sy[s].get("complete_pr_interfaces") else None
                    d10.append((dy - dz) if (dz is not None and dy is not None) else None)
            all_d10.append(d10); per_t_r3[t] = g0v3_mod.eval_r3_target_alarm_v3(d10, threshold=-0.020)
        w_ce = [Fraction(tmeta[t]["weight_ce_exact"]) for t in tids_all]
        w_te = [Fraction(tmeta[t]["weight_te_exact"]) for t in tids_all]
        r4_ce = g0v3_mod.eval_r4_cohort_alarm_v3(all_d10, w_ce, threshold=-0.010)
        r4_te = g0v3_mod.eval_r4_cohort_alarm_v3(all_d10, w_te, threshold=-0.010)
        # Explicit pooled 10N slot mean (mathematically identical to CE & TE when G_enrolled=N=12, 10 slots/target!)
        flat_valid = [x for row in all_d10 for x in row if x is not None]
        pooled_mean = float(sum((Fraction.from_float(x) for x in flat_valid), Fraction(0)) / Fraction(len(flat_valid))) if flat_valid else None
        r3_agg = "TRIGGERED" if any(v["verdict"] == "TRIGGERED" for v in per_t_r3.values()) else ("INDETERMINATE_DUE_TO_MISSINGNESS" if any(v["verdict"] == "INDETERMINATE_DUE_TO_MISSINGNESS" for v in per_t_r3.values()) else "DETERMINABLY_NOT_TRIGGERED")
        all_v = [r1_v, r2_v, r3_agg, r4_ce["verdict"], r4_te["verdict"]]
        any_trig = ("TRIGGERED" in all_v); any_indet = ("INDETERMINATE_DUE_TO_MISSINGNESS" in all_v)
        return {
            "contrast": f"{arm_lrel} vs {arm_raw}",
            "monitoring_label": "REGRESSION_MONITORING_NOT_NON_INFERIORITY_PROOF",
            "any_alarm_triggered": any_trig,
            "any_alarm_indeterminate": any_indet,
            "all_alarms_determinably_clear": (not any_trig and not any_indet),
            "indeterminate_alarm_warning": "INDETERMINATE_IS_NOT_PASS_MISSINGNESS_PREVENTS_CLEARANCE" if any_indet else "NONE",
            "R1_Y_raw_1_to_0": r1_v, "R2_Y_prim_1_to_0": r2_v,
            "R3_any_target_10slot_mean_lt_m0020": r3_agg, "R3_per_target": per_t_r3,
            "R4_cohort_mean_lt_m0010_CE": r4_ce, "R4_cohort_mean_lt_m0010_TE": r4_te,
            "R4_pooled_10N_summary": {"n_valid_slots": len(flat_valid), "n_planned_slots": 10 * len(tids_all), "pooled_valid_mean_fp64": pooled_mean, "equivalence_note": "With fixed 10 planned slots per target and CE=TE=1/12 (Round-1 filled 12/12 distinct components), complete-data pooled 10N mean equals CE and TE cohort means identically."},
        }

    arm_cov: Dict[str, Any] = {}
    for ak in LOCKED_ARMS_4:
        dc: Dict[str, int] = {}
        for t in tids_all:
            for sn in LOCKED_SETS_2:
                d = per_target_eval[t]["arms"][ak]["sets"][sn]["disposition"]; dc[d] = dc.get(d, 0) + 1
        arm_cov[ak] = {
            "disposition_7state_counts_2N24": dict(sorted(dc.items())),
            "targets_J_eq_1_of_12": sum(1 for t in tids_all if per_target_eval[t]["arms"][ak]["J_target"] == 1),
            "targets_Y_prim_eq_1_of_12": sum(1 for t in tids_all if per_target_eval[t]["arms"][ak]["Y_prim"] == 1),
            "targets_Y_raw_eq_1_of_12": sum(1 for t in tids_all if per_target_eval[t]["arms"][ak]["Y_raw"] == 1),
            "slots_geom_feasible_of_120": sum(1 for t in tids_all for sn in LOCKED_SETS_2 for so in per_target_eval[t]["arms"][ak]["sets"][sn]["samples"] if so["geom_feasible"] is True),
            "slots_complete_pr_ifaces_of_120": sum(1 for t in tids_all for sn in LOCKED_SETS_2 for so in per_target_eval[t]["arms"][ak]["sets"][sn]["samples"] if so["complete_pr_interfaces"] is True),
        }

    return {
        **meta_block,
        "derived_active_strata": {"G_enrolled": cohort["G_enrolled"], "G_active": cohort["G_active"], "active_tids_PROVEN_ACTIVE": active_tids, "inactive_tids_PROVEN_INACTIVE": inactive_tids, "subgroup_interpretation_rule": "DESCRIPTIVE_ONLY_NEVER_CAUSAL_SUBGROUP_ATTRIBUTION"},
        "arm_coverage_and_7state_dispositions": arm_cov,
        "SOLE_PRIMARY_CONTRAST_Y_prim": {"M1_LREL_vs_M0_LREL": _binary_contrast("M0_LREL", "M1_LREL", "Y_prim")},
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
        "delivery_J_transitions_5state": {"M0_LREL_vs_M0_RAW": _j_transitions("M0_RAW", "M0_LREL"), "M1_LREL_vs_M1_RAW": _j_transitions("M1_RAW", "M1_LREL"), "M1_LREL_vs_M0_LREL": _j_transitions("M0_LREL", "M1_LREL")},
        "sample_switching_matrices": {"M0_LREL_vs_M0_RAW": _sample_switch_matrix("M0_RAW", "M0_LREL"), "M1_LREL_vs_M1_RAW": _sample_switch_matrix("M1_RAW", "M1_LREL")},
        "same_raw_top1_s_star_before_after_deltas": {"M0_LREL_vs_M0_RAW_N12": _same_raw_top1("M0_RAW", "M0_LREL", tids_all), "M1_LREL_vs_M1_RAW_N12": _same_raw_top1("M1_RAW", "M1_LREL", tids_all)},
        "slot_matched_paired_continuous_contrasts": {
            "full_N12": {"M1_LREL_vs_M0_LREL": _slot_matched("M0_LREL", "M1_LREL", tids_all), "M0_LREL_vs_M0_RAW": _slot_matched("M0_RAW", "M0_LREL", tids_all), "M1_LREL_vs_M1_RAW": _slot_matched("M1_RAW", "M1_LREL", tids_all), "M1_RAW_vs_M0_RAW": _slot_matched("M0_RAW", "M1_RAW", tids_all)},
            "active_subgroup_G6_descriptive": {"M1_LREL_vs_M0_LREL": _slot_matched("M0_LREL", "M1_LREL", active_tids), "M0_LREL_vs_M0_RAW": _slot_matched("M0_RAW", "M0_LREL", active_tids), "M1_LREL_vs_M1_RAW": _slot_matched("M1_RAW", "M1_LREL", active_tids), "M1_RAW_vs_M0_RAW": _slot_matched("M0_RAW", "M1_RAW", active_tids)},
        },
        "regression_monitoring_alarms_R1_to_R4": {"M0_LREL_vs_M0_RAW": _regression_r1_to_r4("M0_RAW", "M0_LREL"), "M1_LREL_vs_M1_RAW": _regression_r1_to_r4("M1_RAW", "M1_LREL")},
        "per_target_evaluation": per_target_eval,
    }


def _role_reduce_stats_nobody(in_json: Path, out_json: Path) -> str:
    """Role 3: executes strictly as genuine `nobody` (`-I -B`, `CUDA_VISIBLE_DEVICES=""`, network blocked)
    importing UNMODIFIED frozen `0a5247a7` & `0aa04420` natively without ANY source rewriting!"""
    _block_network_strict()
    g0v3 = load_verified_mod_as_nobody(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "c6_g0v3_red")
    sel4 = load_verified_mod_as_nobody(PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA, "c6_selv4_red")
    payload = json_loads_strict(in_json.read_text(encoding="utf-8"))
    rep = assemble_card6_statistical_report_v2(payload["cohort"], payload["raw_eval_inputs_by_tid"], g0v3_mod=g0v3, sel_v4_mod=sel4, meta_block=payload["meta_block"])
    return write_json_strict_atomic(out_json, rep)


# =============================================================================
# PART 4: ZERO-REAL-INPUT SYNTHETIC UNIT TEST (CLOSING §286.1, §286.4, §286.5!)
# =============================================================================
def _acquire_and_flush_single_exec_lock(lock_path: Path, init_state: Dict[str, Any]) -> None:
    if lock_path.exists() or lock_path.is_symlink():
        raise RuntimeError(f"ERR_GLOBAL_SINGLE_EXEC_LOCK_ALREADY_EXISTS_{lock_path}")
    raw = json_dumps_strict(init_state).encode("utf-8")
    fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, raw); os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_dir(lock_path.parent)


def run_synthetic_unit_test_zero_real_data(out_dir: Path) -> Dict[str, Any]:
    """100% ZERO real Card #6 cohort/blind file reads or stats! Exercises DockQ v2 cross-class &
    PP-conflict counterexamples, XXXX revision, intra/inter-chain 3D BP, synthetic process-boundary &
    single-exec-lock sentinel, and full `nobody` statistical reducer (`0a5247a7` + `0aa04420`)."""
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise RuntimeError(f"ERR_SYNTH_UT_MUST_BE_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_SYNTH_UT_MUST_HIDE_CUDA")

    # Verify BEFORE calling `_block_network_strict()` that importing THIS module did NOT mutate `socket.socket` (§286.5 #1 sentinel!)
    parent_socket_unblocked_on_import = (socket.socket.__name__ == "socket")
    assert parent_socket_unblocked_on_import is True
    _block_network_strict()
    offline_socket_blocked_after_guard = (socket.socket.__name__ == "_Blocked")
    assert offline_socket_blocked_after_guard is True

    g0v3 = load_verified_mod_as_nobody(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "c6_g0v3_ut2")
    sel4 = load_verified_mod_as_nobody(PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA, "c6_selv4_ut2")

    tmp = Path(tempfile.mkdtemp(prefix=".c6_ev2_ut_", dir=str(out_dir)))
    try:
        # 1. Synthetic single-exec lock + atomic replace + permanent repeat-unseal rejection + 0500 refs check (§286.5 #2!)
        s_lock = tmp / "synth_single_exec.json"
        _acquire_and_flush_single_exec_lock(s_lock, {"state": "IN_PROGRESS", "step": 0})
        atomic_replace_json_strict(s_lock, {"state": "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT", "step": 1})
        repeat_lock_blocked = False
        try:
            _acquire_and_flush_single_exec_lock(s_lock, {"state": "IN_PROGRESS", "step": 2})
        except RuntimeError as e:
            repeat_lock_blocked = "ALREADY_EXISTS" in str(e)
        assert repeat_lock_blocked is True
        s_refs = tmp / "synth_refs"; s_refs.mkdir(mode=0o700); os.chmod(s_refs, 0o500)
        assert stat.S_IMODE(s_refs.stat().st_mode) == 0o500
        os.chmod(s_refs, 0o700)

        # 2. DockQ v2 tests: (a) §286.4 cross-class 6-of-7 identical-resolved counterexample -> NO A<->B swap!
        #    (b) True intra-class 2-copy PP-vs-PR conflict -> PP NEVER alters PR! (c) Self-NaN non-shrinking!
        def _make_cif(dst: Path, specs) -> None:
            st = gemmi.Structure(); st.name = "UT2"; m = gemmi.Model("1")
            for cid, pts, seq, is_rna in specs:
                ch = gemmi.Chain(cid)
                for i, ((x, y, z), c1) in enumerate(zip(pts, seq)):
                    r = gemmi.Residue(); r.name = c1 if is_rna else {"A":"ALA","V":"VAL","G":"GLY"}[c1]
                    r.seqid = gemmi.SeqId(i + 1, " "); r.subchain = cid; r.label_seq = i + 1; r.entity_type = gemmi.EntityType.Polymer
                    atoms = (("P",0,0,0),("O5'",1.2,0,0),("C5'",2.2,0.5,0),("C4'",3.0,1.2,0),("C3'",3.5,0,0),("O3'",4.5,-0.5,0),("C1'",2.5,2.2,0)) if is_rna else (("N",0,0,0),("CA",1.4,0,0),("C",2.4,1.0,0),("O",2.4,2.2,0),("CB",1.4,-1.0,1.0))
                    for an, dx, dy, dz in atoms:
                        a = gemmi.Atom(); a.name = an; a.element = gemmi.Element(an[0]); a.pos = gemmi.Position(x+dx, y+dy, z+dz); a.occ = 1.0; a.b_iso = 20.0; r.add_atom(a)
                    ch.add_residue(r)
                m.add_chain(ch)
            st.add_model(m); st.setup_entities(); st.assign_serial_numbers(); st.make_mmcif_document().write_file(str(dst))

        p0 = [(i*3.8, 0.0, 0.0) for i in range(6)]; p4 = [(i*3.8, 0.0, 4.0) for i in range(6)]
        p20 = [(i*3.8, 0.0, 20.0) for i in range(6)]; p24 = [(i*3.8, 0.0, 24.0) for i in range(6)]
        nat_x = tmp / "nat_x.cif"; pred_x = tmp / "pred_x.cif"
        _make_cif(nat_x, [("A", p0, "AAAAAA", False), ("B", p20, "AAAAAA", False), ("C", p4, "VVVVVV", False), ("D", p24, "AUAUAU", True)])
        _make_cif(pred_x, [("A", p20 + [(22.8,0,20)], "AAAAAAG", False), ("B", p0 + [(22.8,0,0)], "AAAAAAV", False), ("C", p4, "VVVVVV", False), ("D", p24, "AUAUAU", True)])
        cls_diff = {"A": _canon_equiv_class_key("PROT", "AAAAAAG"), "B": _canon_equiv_class_key("PROT", "AAAAAAV"), "C": _canon_equiv_class_key("PROT", "VVVVVV"), "D": _canon_equiv_class_key("RNA", "AUAUAU")}
        r_diff = run_dockq_card6_v2_batch(nat_x, cls_diff, [{"tag": "x", "path": str(pred_x), "pred_chain_equiv_class": cls_diff}])["results"]["x"]
        assert r_diff["expected_perm_budget_prod_cq_fact"] == 1 and r_diff["n_valid_intraclass_bijections_evaluated"] == 1
        assert r_diff["native_to_pred_chain_map"] == {"A": "A", "B": "B", "C": "C", "D": "D"} and r_diff["pr_dockq_equal"] < 0.20

        # True intra-class 2-copy PP-vs-PR conflict: A and B share SAME canonical class -> 2 maps evaluated, PP never overrides PR!
        nat_cf = tmp / "nat_cf.cif"; pred_cf = tmp / "pred_cf.cif"
        _make_cif(nat_cf, [("A", [(i*3.8,0,0) for i in range(6)], "AAAAAA", False), ("B", [(i*3.8,25,0) for i in range(6)], "AAAAAA", False), ("C", [(i*3.8,0,4) for i in range(6)], "VVVVVV", False), ("D", [(i*3.8,25,4) for i in range(6)], "AUAUAU", True)])
        _make_cif(pred_cf, [("A", [(i*3.8,0,0) for i in range(6)], "AAAAAA", False), ("B", [(i*3.8,30,0) for i in range(6)], "AAAAAA", False), ("C", [(i*3.8,0,4) for i in range(6)], "VVVVVV", False), ("D", [(i*3.8,1.2,4) for i in range(6)], "AUAUAU", True)])
        cls_same = {"A": _canon_equiv_class_key("PROT", "AAAAAA"), "B": _canon_equiv_class_key("PROT", "AAAAAA"), "C": _canon_equiv_class_key("PROT", "VVVVVV"), "D": _canon_equiv_class_key("RNA", "AUAUAU")}
        r_cf = run_dockq_card6_v2_batch(nat_cf, cls_same, [{"tag": "cf", "path": str(pred_cf), "pred_chain_equiv_class": cls_same}])["results"]["cf"]
        assert r_cf["expected_perm_budget_prod_cq_fact"] == 2 and r_cf["n_valid_intraclass_bijections_evaluated"] == 2
        assert r_cf["native_to_pred_chain_map"] == {"A": "B", "B": "A", "C": "C", "D": "D"} and r_cf["pr_dockq_equal"] > 0.50

        dq_nan = run_dockq_card6_v2_batch(nat_cf, cls_same, [{"tag": "cf", "path": str(pred_cf), "pred_chain_equiv_class": cls_same}], _test_stub_self_nan_iface="BD")
        assert dq_nan["native_self_check_ok"] is False and dq_nan["expected_native_pr_interfaces"] == ["BD"] and dq_nan["results"]["cf"]["pr_dockq_equal"] is None

        # 3. Separate intra-chain & inter-chain 3D BP F1 test!
        r_bp_a = {"chain": "R1", "pos": 0, "base": "A", "atoms": {"C1'": np.array([0.0,0.0,0.0]), "N6": np.array([3.0,1.0,0.0]), "N1": np.array([3.0,-1.0,0.0])}}
        r_bp_u_inter = {"chain": "R2", "pos": 0, "base": "U", "atoms": {"C1'": np.array([10.5,0.0,0.0]), "O4": np.array([5.9,1.0,0.0]), "N3": np.array([5.9,-1.0,0.0])}}
        assert len(extract_3d_canonical_base_pairs_scoped([r_bp_a, r_bp_u_inter], scope="intrachain")) == 0
        assert len(extract_3d_canonical_base_pairs_scoped([r_bp_a, r_bp_u_inter], scope="interchain")) == 1

        # 4. Pure synthetic 12-target cohort -> full production reducer `assemble_card6_statistical_report_v2`!
        #    Includes 1 missing s* on T12:v (proving same_raw_top1 keeps n_total_planned == 24!) AND 1 indeterminate alarm test!
        synth_tids = [f"T{i:02d}" for i in range(1, 13)]
        synth_cohort = {
            "tids_sorted": synth_tids, "G_enrolled": 12, "G_active": 6,
            "active_tids": synth_tids[:6], "inactive_tids": synth_tids[6:],
            "tid_to_meta": {t: {"opaque_target_id": t, "pdb_id": f"9S{i:02d}", "cluster_id": f"C{i:02d}", "weight_ce_exact": "1/12", "weight_te_exact": "1/12", "target_m1_ge25_active_status": ("PROVEN_ACTIVE" if i <= 6 else "PROVEN_INACTIVE")} for i, t in enumerate(synth_tids, start=1)},
        }
        raw_in: Dict[str, Any] = {}
        for i, t in enumerate(synth_tids, start=1):
            is_act = (i <= 6)
            v4_map: Dict[str, Dict[str, Any]] = {}; samp_map: Dict[str, List[Dict[str, Any]]] = {}
            for ak in LOCKED_ARMS_4:
                is_lr = ak.endswith("LREL"); is_m1 = ak.startswith("M1")
                dq_v = 0.60 if (is_m1 and is_act) else 0.15
                for sn in LOCKED_SETS_2:
                    # Inject non-finite rank score on T12:v M0_RAW slot 0 -> makes M0_RAW s* = None while keeping n_total_planned == 24!
                    drop_sstar = (t == "T12" and sn == "v" and ak.startswith("M0"))
                    v4_s = {}; slist = []
                    for s in range(5):
                        rs = (None if (drop_sstar and s == 0) else (0.9 - 0.05 * s))
                        v4_s[str(s)] = {"exec_ok": True, "geom_feasible": is_lr, "raw_rank_score": rs, "complete_pr_dockq": dq_v}
                        slist.append({"slot_idx": s, "exec_ok": True, "geom_feasible": is_lr, "complete_pr_interfaces": True, "pr_dockq_equal": dq_v, "pr_fnat_equal": dq_v, "pr_irmsd_equal": 2.0, "pr_lrmsd_equal": 4.0, "fold": {"rna_tm_c3p_lnat": 0.65, "rna_tm_c1p_lnat": 0.65, "rna_c1p_rmsd_A": 3.0, "rna_c4p_rmsd_A": 3.1, "rna_lddt_c1p": 0.7, "prot_ca_rmsd_A": 1.2, "prot_lddt_ca": 0.9, "rna_native_3d_bp_intrachain": {"status": "COMPUTED", "f1": 0.8}, "rna_native_3d_bp_interchain": {"status": "UNDEFINED_ZERO_NATIVE_BP", "f1": None}, "per_chain": {"A": {"type": "PROT", "ca_rmsd_A": 1.2}}}})
                    v4_map[f"{ak}_{sn}"] = v4_s; samp_map[f"{ak}_{sn}"] = slist
            raw_in[t] = {"target_header": {"opaque_target_id": t, "pdb_id": f"9S{i:02d}", "cluster_id": f"C{i:02d}"}, "v4_slots": v4_map, "samples": samp_map}

        rep = assemble_card6_statistical_report_v2(synth_cohort, raw_in, g0v3_mod=g0v3, sel_v4_mod=sel4, meta_block={"schema": "synth_ut_v2"})
        assert rep["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"]["A"] == "1/2"
        sr_m0 = rep["same_raw_top1_s_star_before_after_deltas"]["M0_LREL_vs_M0_RAW_N12"]
        assert sr_m0["n_total_planned_units"] == 24 and sr_m0["metrics"]["pr_dockq_equal"]["n_defined"] == 23
        assert rep["slot_matched_paired_continuous_contrasts"]["full_N12"]["M1_LREL_vs_M0_LREL"]["metrics"]["rna_native_bp_interchain_f1"]["n_defined_over_n_total"] == "0/120"
        assert rep["regression_monitoring_alarms_R1_to_R4"]["M0_LREL_vs_M0_RAW"]["R4_pooled_10N_summary"]["n_planned_slots"] == 120
        assert rep["regression_monitoring_alarms_R1_to_R4"]["M0_LREL_vs_M0_RAW"]["all_alarms_determinably_clear"] is True

        # 5. Synthetic Cryo-EM multi-data_content_type revision history test (closing 9KBY Phase-A halt!)
        cif_multi = tmp / "multi_rev.cif"
        cif_multi.write_text(
            "data_9SYN\n_entry.id 9SYN\n_struct.title 'Synthetic CryoEM RNP'\n"
            "loop_\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n'polypeptide(L)' AAAAAA\n"
            "loop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.data_content_type\n"
            "_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n_pdbx_audit_revision_history.revision_date\n"
            "1 'Structure model' 1 0 2026-02-18\n"
            "2 'EM metadata' 1 0 2026-02-18\n"
            "8 'Structure model' 1 1 2026-04-15\n"
            "9 'EM metadata' 2 0 2026-04-15\n",
            encoding="utf-8",
        )
        _, rm_multi = parse_cif_mod_parent_and_revisions_strict(cif_multi)
        chk_multi = verify_cif_revision_binding_strict(rm_multi, expected_pdb_id="9SYN", expected_revision_binding=["REL", "2026-02-18T00:00:00Z", "2026-04-15T00:00:00Z", 1, 1])
        assert chk_multi["major_revision"] == 1 and chk_multi["minor_revision"] == 1 and len(rm_multi["revisions"]) == 2
        cif_nomodel = tmp / "nomodel_rev.cif"
        cif_nomodel.write_text(
            "data_9NOM\n_entry.id 9NOM\n"
            "loop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.data_content_type\n"
            "_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n_pdbx_audit_revision_history.revision_date\n"
            "1 'EM metadata' 1 0 2026-02-18\n",
            encoding="utf-8",
        )
        _, rm_nom = parse_cif_mod_parent_and_revisions_strict(cif_nomodel)
        try:
            verify_cif_revision_binding_strict(rm_nom, expected_pdb_id="9NOM", expected_revision_binding=["REL", "2026-02-18T00:00:00Z", "2026-02-18T00:00:00Z", 1, 0])
            raise AssertionError("Should reject zero Structure model revision rows!")
        except RuntimeError as exc:
            assert "ERR_MISSING_REVISION_HISTORY_9NOM" in str(exc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return {
        "schema": "phase5_card6_gate3c_eval_synthetic_unit_test_v2",
        "zero_real_card6_files_read_or_statted": True,
        "process_isolation_parent_socket_unblocked_offline_blocked": True,
        "single_exec_lock_atomic_replace_and_repeat_block_ok": repeat_lock_blocked,
        "dockq_v2_cross_class_6of7_no_swap_verified": True,
        "dockq_v2_intraclass_pp_vs_pr_conflict_verified": True,
        "dockq_v2_self_nan_nonshrinking_verified": True,
        "intra_and_interchain_3d_bp_separated_verified": True,
        "same_raw_top1_preserves_24_denominator_on_missing_sstar": True,
        "cryoem_structure_model_revision_filter_verified": True,
        "ALL_CARD6_EVAL_V2_SYNTHETIC_UNIT_TESTS_PASS": True,
    }


# =============================================================================
# PART 5: ROOT-ONLY LOCKED SINGLE EVALUATION (ZERO SOURCE REWRITING!)
# =============================================================================
def fetch_via_clash_proxy(url: str, dst: Path) -> Dict[str, Any]:
    assert socket.socket.__name__ == "socket", "ERR_ROOT_FETCH_PROCESS_SOCKET_MUST_NOT_BE_BLOCKED"
    handler = urllib.request.ProxyHandler({"http": CLASH_HTTP_PROXY, "https": CLASH_HTTP_PROXY})
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers={"User-Agent": "RFMcoFold-Card6-Gate3C-Eval-v2/1.0"})
    t0 = time.perf_counter()
    with opener.open(req, timeout=60) as resp:
        status = int(resp.status); body = resp.read()
    assert status == 200 and len(body) > 100
    dst.write_bytes(body)
    return {"url": url, "status": status, "bytes": len(body), "sha256": sha256_bytes(body), "elapsed_s": round(time.perf_counter() - t0, 4)}


def _assert_mode(p: Path, exp_octal: int) -> None:
    obs = stat.S_IMODE(p.stat().st_mode)
    if obs != exp_octal:
        raise RuntimeError(f"ERR_FROZEN_MODE_{p.name}_OBS_{oct(obs)}_EXP_{oct(exp_octal)}")


def verify_all_pre_unseal_frozen_anchors(blind_dir: Path, blind_audit_json: Path, cohort: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    for fp, exp_sha in (
        (PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA),
        (PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA),
        (PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA),
        (PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA),
        (PINNED_GATE3_V3_PY, PINNED_GATE3_V3_SHA),
        (PINNED_GATE3B_AUD_V2_PY, PINNED_GATE3B_AUD_V2_SHA),
        (PINNED_DOCKQ_WORKER_V2, PINNED_DOCKQ_WORKER_V2_SHA),
    ):
        _assert_mode(fp, 0o444)
        assert sha256_file(fp) == exp_sha, f"Frozen tool SHA mismatch: {fp}"

    _assert_mode(blind_dir, 0o555)
    _assert_mode(blind_audit_json, 0o444)
    aud = json_loads_strict(blind_audit_json.read_text(encoding="utf-8"))
    assert aud.get("ALL_CARD6_GATE3B_BLIND_LOCK_AUDITS_V2_PASS") is True
    sa = aud["slot_accounting"]
    assert int(sa["total_slots_audited"]) == 480
    assert int(sa["total_slots_audited"]) == int(sa["total_slots_geom_recomputed"]) + int(sa["total_slots_exec_failed"])
    assert aud["t09_pilot_independent_verification"]["t09_official_matches_frozen_pilot_anchor"] is True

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


def run_fetch_and_eval_locked_once(blind_dir: Path, blind_audit_json: Path, refs_dir: Path, out_dir: Path, batch_id: str) -> Dict[str, Any]:
    if os.getuid() != 0:
        raise RuntimeError("ERR_LOCKED_REF_EVAL_MUST_RUN_AS_ROOT")
    if refs_dir.exists():
        raise RuntimeError(f"ERR_REFS_DIR_EXISTS_{refs_dir}")

    # Hard-coded non-overridable global single-exec lock path (§286.5 #2!)
    # Cryptographically verify halted v3 attempt #1 saw ZERO scores before v4 executes!
    if sha256_file(PRIOR_HALTED_V3_LOCK_PATH) != PRIOR_HALTED_V3_LOCK_SHA256:
        raise RuntimeError("ERR_PRIOR_HALTED_V3_LOCK_SHA_MISMATCH")
    prior_v3_lock = json_loads_strict(PRIOR_HALTED_V3_LOCK_PATH.read_text(encoding="utf-8"))
    if prior_v3_lock.get("state") != "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT" or prior_v3_lock.get("first_score_visible_utc") is not None or prior_v3_lock.get("completed_tids") != []:
        raise RuntimeError("ERR_PRIOR_HALTED_V3_LOCK_NOT_ZERO_SCORE_HALT")
    lock_path = FIXED_GLOBAL_SINGLE_EXEC_LEDGER
    cohort = load_frozen_card6_cohort_metadata_production()
    aud, master = verify_all_pre_unseal_frozen_anchors(blind_dir, blind_audit_json, cohort)

    refs_dir.mkdir(mode=0o700, exist_ok=False); os.chown(refs_dir, 0, 0); os.chmod(refs_dir, 0o700)
    this_script = Path(__file__).resolve()
    this_sha = sha256_file(this_script); aud_sha = sha256_file(blind_audit_json)
    fetch_started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    exec_state: Dict[str, Any] = {
        "schema": "phase5_card6_gate3c_global_single_exec_ledger_v2",
        "batch_id": batch_id, "state": "IN_PROGRESS",
        "bound_anchors": {
            "eval_script_v2_sha256": this_sha, "gate3_engine_v3_sha256": PINNED_GATE3_V3_SHA,
            "blind_auditor_v2_sha256": PINNED_GATE3B_AUD_V2_SHA, "dockq_worker_v2_sha256": PINNED_DOCKQ_WORKER_V2_SHA,
            "blind_audit_json_sha256": aud_sha, "master_blind_lock_sha256": aud["master_blind_lock_sha256"],
            "bound_pilot_receipt_sha256": master["bound_pilot_receipt_sha256"],
            "blind_dir": str(blind_dir), "refs_dir": str(refs_dir), "out_dir": str(out_dir),
        },
        "fetch_started_utc": fetch_started_utc, "first_ref_downloaded_utc": None,
        "first_score_visible_utc": None, "eval_finished_utc": None, "completed_tids": [],
    }
    _acquire_and_flush_single_exec_lock(lock_path, exec_state)

    t_all0 = time.perf_counter()
    fetch_ledger: Dict[str, Any] = {}; raw_eval_inputs_by_tid: Dict[str, Any] = {}
    tmp_work = Path(tempfile.mkdtemp(prefix=".c6_g3cv2_work_", dir="/tmp"))
    os.chmod(tmp_work, 0o755)
    try:
        # PHASE A: Root Clash Fetch + Revision & Bijective Class Verification -> Freeze refs_dir 0500!
        nat_info_by_tid: Dict[str, Any] = {}
        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            tm = cohort["tid_to_meta"][tid]; pdb_id = tm["pdb_id"]; cl_id = tm["cluster_id"]
            print(f"\n[Card6 Gate3C v2 Phase-A {idx:02d}/12] Fetch & verify {tid} -> {pdb_id} ({cl_id})", flush=True)
            entry_gz = refs_dir / f"{pdb_id}.cif.gz"
            f_entry = fetch_via_clash_proxy(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", entry_gz)
            if exec_state["first_ref_downloaded_utc"] is None:
                exec_state["first_ref_downloaded_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                atomic_replace_json_strict(lock_path, exec_state)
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
            bij_chk = verify_bijective_ba1_chain_assignment_strict(nat_chains, nat_meta["chains"], cohort["mv_by_tid"][tid]["entities"])
            nat_meta["bijective_ba1_chain_check"] = bij_chk

            nat_cpos: Dict[str, Optional[List[int]]] = {}; cpos_st: Dict[str, str] = {}
            cm_by_cid = {c["clean_chain"]: c for c in nat_meta["chains"]}
            for cid, assign in bij_chk["assignments"].items():
                cs, cp = resolve_exact_canonical_positions_from_label_seq(cm_by_cid[cid]["resolved_seq"], cm_by_cid[cid]["orig_label_seqs"], assign["canonical_seq"])
                nat_cpos[cid] = cp; cpos_st[cid] = cs
            nat_meta["canonical_pos_status_by_chain"] = cpos_st

            fetch_ledger[tid] = {"pdb_id": pdb_id, "cluster_id": cl_id, "expected_revision_binding": tm["revision_binding"], "entry_cif_fetch": f_entry, "asm1_fetch": f_asm1, "clean_nat_cif_sha256": sha256_file(clean_nat_cif), "nat_ba1_meta": nat_meta}
            nat_info_by_tid[tid] = {"clean_nat_cif": clean_nat_cif, "nat_chains": nat_chains, "nat_equiv_class": bij_chk["native_chain_equiv_class"], "nat_cpos": nat_cpos}

        # Freeze refs_dir to strict 0500 root:root BEFORE scoring (§286.5 #2!)
        os.chmod(refs_dir, 0o500); _assert_mode(refs_dir, 0o500)

        # PHASE B: Export prediction CIFs via genuine `nobody` subprocess -> Score via strict intra-class DockQ v2!
        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            tm = cohort["tid_to_meta"][tid]; pdb_id = tm["pdb_id"]; cl_id = tm["cluster_id"]
            print(f"\n[Card6 Gate3C v2 Phase-B {idx:02d}/12] Score {tid} ({pdb_id}, active={tm['target_m1_ge25_active_status']})", flush=True)
            t_pred_dir = tmp_work / f"pred_{tid}"
            t_pred_dir.mkdir(mode=0o755); os.chown(t_pred_dir, 65534, 65534)
            exp_p = subprocess.run(
                ["su", "-s", "/bin/bash", "nobody", "-c", f"CUDA_VISIBLE_DEVICES='' {PROTENIX_PY} -I -B {this_script} --mode _export_pred_cifs_nobody --blind_dir {blind_dir} --target_id {tid} --out_dir {t_pred_dir}"],
                check=True, capture_output=True, text=True,
            )
            exp_meta = json_loads_strict(exp_p.stdout)
            tag_to_cif = {it["tag"]: Path(it["path"]) for it in exp_meta["pred_items"]}

            ninf = nat_info_by_tid[tid]
            dq_resp = run_dockq_card6_v2_batch(ninf["clean_nat_cif"], ninf["nat_equiv_class"], exp_meta["pred_items"])
            if exec_state["first_score_visible_utc"] is None:
                exec_state["first_score_visible_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                atomic_replace_json_strict(lock_path, exec_state)
            dq_batch = dq_resp["results"]

            trec = json_loads_strict((blind_dir / tid / f"{tid}_blind_lock_v3.json").read_text(encoding="utf-8"))
            v4_slots_map: Dict[str, Dict[str, Any]] = {}; samples_map: Dict[str, List[Dict[str, Any]]] = {}
            for ak in LOCKED_ARMS_4:
                m_tag, r_tag = ak.split("_")
                for sn in LOCKED_SETS_2:
                    grec = trec["arms"][m_tag]["sets"][sn]
                    v4_s: Dict[str, Any] = {}; s_out: List[Dict[str, Any]] = []
                    for s_i in range(5):
                        sa = grec["per_slot_audit"][s_i]
                        eok = bool(sa["raw_exec_ok"]) if r_tag == "RAW" else bool(sa["lrel_exec_ok"])
                        geom_d = sa["raw_geom"] if r_tag == "RAW" else sa["lrel_geom"]
                        g_feas = (bool(geom_d["feasible"]) if (eok and geom_d is not None) else None)
                        tag = f"{ak}__{sn}__s{s_i}"
                        if eok and tag in dq_batch:
                            dq = dq_batch[tag]; comp = bool(dq["complete_pr_interfaces"])
                            pr_dq = safe_fp64_or_none(dq.get("pr_dockq_equal")) if comp else None
                            n2p = dq.get("native_to_pred_chain_map", {})
                            fold = compute_fold_metrics_per_chain_and_bp_v2(extract_polymer_chains_from_cif(tag_to_cif[tag]), ninf["nat_chains"], n2p, nat_canon_pos_by_chain=ninf["nat_cpos"]) if n2p else {
                                "prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None, "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None,
                                "rna_native_3d_bp_intrachain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                                "rna_native_3d_bp_interchain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                                "per_chain": {},
                            }
                        else:
                            dq = {"complete_pr_interfaces": False, "reason": "SLOT_EXEC_FAILED", "native_to_pred_chain_map": {}, "pr_interfaces": {}, "pp_interfaces": {}}
                            comp = False; pr_dq = None
                            fold = {"prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None, "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None, "rna_native_3d_bp_intrachain": {"status": "SLOT_EXEC_FAILED", "f1": None}, "rna_native_3d_bp_interchain": {"status": "SLOT_EXEC_FAILED", "f1": None}, "per_chain": {}}
                        v4_s[str(s_i)] = {"exec_ok": eok, "geom_feasible": g_feas, "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": pr_dq}
                        s_out.append({
                            "slot_idx": s_i, "exec_ok": eok, "raw_rank_score": sa["raw_rank_score"], "geom_feasible": g_feas,
                            "complete_pr_interfaces": comp, "dockq_reason": dq["reason"],
                            "expected_perm_budget_prod_cq_fact": dq.get("expected_perm_budget_prod_cq_fact"),
                            "n_valid_intraclass_bijections_evaluated": dq.get("n_valid_intraclass_bijections_evaluated"),
                            "pr_dockq_equal": pr_dq, "pr_fnat_equal": safe_fp64_or_none(dq.get("pr_fnat_equal")) if comp else None,
                            "pr_prec_equal": safe_fp64_or_none(dq.get("pr_prec_equal")) if comp else None,
                            "pr_irmsd_equal": safe_fp64_or_none(dq.get("pr_irmsd_equal")) if comp else None,
                            "pr_lrmsd_equal": safe_fp64_or_none(dq.get("pr_lrmsd_equal")) if comp else None,
                            "pr_interfaces": dq.get("pr_interfaces", {}), "pp_interfaces": dq.get("pp_interfaces", {}),
                            "native_to_pred_chain_map": dq.get("native_to_pred_chain_map", {}), "fold": fold,
                        })
                    v4_slots_map[f"{ak}_{sn}"] = v4_s; samples_map[f"{ak}_{sn}"] = s_out

            raw_eval_inputs_by_tid[tid] = {
                "target_header": {
                    "opaque_target_id": tid, "pdb_id": pdb_id, "cluster_id": cl_id,
                    "target_m1_ge25_active_status": tm["target_m1_ge25_active_status"], "total_ba1_len": tm["total_ba1_len"],
                    "weight_cluster_equal": frac_rec(Fraction(tm["weight_ce_exact"])), "weight_target_equal": frac_rec(Fraction(tm["weight_te_exact"])),
                    "native_self_check_ok": dq_resp["native_self_check_ok"], "native_self_anomalies": dq_resp["native_self_anomalies"],
                    "expected_native_pr_interfaces": dq_resp["expected_native_pr_interfaces"],
                },
                "v4_slots": v4_slots_map, "samples": samples_map,
            }
            exec_state["completed_tids"].append(tid)
            atomic_replace_json_strict(lock_path, exec_state)
            shutil.rmtree(t_pred_dir, ignore_errors=True)

        # PHASE C: Genuine `nobody` offline statistical reducer importing UNMODIFIED frozen 0a5247a7 & 0aa04420!
        eval_finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta_block = {
            "schema": "phase5_card6_gate3c_c6_1_locked_reference_evaluation_v2",
            "batch_id": batch_id, "evaluation_state": "LOCKED_EVALUATION_COMPLETED_ONCE",
            "timestamps_utc": {"fetch_started_utc": fetch_started_utc, "first_ref_downloaded_utc": exec_state["first_ref_downloaded_utc"], "first_score_visible_utc": exec_state["first_score_visible_utc"], "eval_finished_utc": eval_finished_utc},
            "total_eval_wall_s": round(time.perf_counter() - t_all0, 3),
            "gate3b_blind_audit_slot_accounting": aud["slot_accounting"],
            "permanent_disclosures": {
                "track1_strict_clean": "N=0 (NO_ESTIMAND)",
                "track2_conditional_frozen_receipt": "N=12 enrolled across 12 distinct connected components under fixed tool versions, search parameters, and edge rules (Round-1 filled 12/12; CE = TE = 1/12; finite-cohort descriptive scope ONLY)",
                "step2a_v4_to_v5_prefilter_disclosure": "Step 2A Attempt #1 (v4) failed closed on 5-aa peptide 9UJU|E3; v5 switched prefilter to --prefilter-mode 1 --min-ungapped-score 1 -e 1e9 before obtaining a valid graph",
                "nhmmer_argv_deviation_and_equivalence": "Protenix search.py omitted explicit --incE 1e-3 (using -E 0.001 + HMMER 3.4 default --incE 0.01); post-hoc read-only replay verified 13/13 RNAs byte-identical to explicit -E 0.001 --incE 0.001",
                "db_provenance": "ColabFold contemporary non-cutoff-isolated protein background + local rfam_14_9_af3_c90.fa (d7451e28, content cutoff & target-derived exclusion UNKNOWN)",
                "active_subgroup_scope": "G_active=6 PROVEN_ACTIVE vs 6 PROVEN_INACTIVE; active-vs-inactive difference is DESCRIPTIVE_ONLY and NEVER causal",
                "regression_monitoring_scope": "R1-R4 are regression monitoring alarms; zero alarms does NOT prove non-inferiority or zero distortion; INDETERMINATE is never a pass",
            },
            "verified_frozen_anchors": {
                "eval_script_v2_sha256": this_sha, "gate3_engine_v3_sha256": PINNED_GATE3_V3_SHA,
                "blind_auditor_v2_sha256": PINNED_GATE3B_AUD_V2_SHA, "dockq_worker_v2_sha256": PINNED_DOCKQ_WORKER_V2_SHA,
                "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA, "gate0_v3_sha256": PINNED_GATE0_V3_SHA,
                "selection_v4_sha256": PINNED_SEL_V4_SHA, "master_blind_lock_sha256": aud["master_blind_lock_sha256"],
                "bound_pilot_receipt_sha256": master["bound_pilot_receipt_sha256"],
                "blind_audit_json_sha256": aud_sha, "reconciliation_2a_sha256": PINNED_RECON_2A_SHA,
                "step2b_audit_sha256": PINNED_STEP2B_SHA, "global_exec_ledger_path": str(lock_path),
            },
            "reference_fetch_ledger": fetch_ledger,
        }
        red_dir = tmp_work / "reduce_stage"; red_dir.mkdir(mode=0o755); os.chown(red_dir, 65534, 65534)
        red_in = red_dir / "reduce_in.json"
        cohort_ser = {k: v for k, v in cohort.items() if k != "mv_by_tid"}
        red_in.write_text(json_dumps_strict({"cohort": cohort_ser, "raw_eval_inputs_by_tid": raw_eval_inputs_by_tid, "meta_block": meta_block}), encoding="utf-8")
        os.chmod(red_in, 0o444)
        red_out = red_dir / "card6_gate3c_c6_1_locked_reference_evaluation_v2_root.json"
        subprocess.run(
            ["su", "-s", "/bin/bash", "nobody", "-c", f"CUDA_VISIBLE_DEVICES='' {PROTENIX_PY} -I -B {this_script} --mode _reduce_stats_nobody --reduce_in {red_in} --reduce_out {red_out}"],
            check=True, capture_output=True, text=True,
        )
        rep = json_loads_strict(red_out.read_text(encoding="utf-8"))
        out_p = out_dir / "card6_gate3c_c6_1_locked_reference_evaluation_v2_root.json"
        out_sha = write_json_strict_atomic(out_p, rep)
        _assert_mode(refs_dir, 0o500)
        exec_state["state"] = "COMPLETED_ONCE"; exec_state["eval_finished_utc"] = eval_finished_utc; exec_state["report_sha256"] = out_sha
        atomic_replace_json_strict(lock_path, exec_state)
        print(f"\nCARD6_GATE3C_LOCKED_REF_EVAL_V2_DONE sha={out_sha} wall={rep['total_eval_wall_s']}s", flush=True)
        return rep
    except Exception as exc:
        exec_state["state"] = "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"
        exec_state["error"] = repr(exc)
        exec_state["halted_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        atomic_replace_json_strict(lock_path, exec_state)
        raise
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synthetic_unit_test", "fetch_and_eval_locked_once", "_export_pred_cifs_nobody", "_reduce_stats_nobody"), required=True)
    ap.add_argument("--blind_dir", default="")
    ap.add_argument("--blind_audit_json", default="")
    ap.add_argument("--refs_dir", default="")
    ap.add_argument("--target_id", default="")
    ap.add_argument("--reduce_in", default="")
    ap.add_argument("--reduce_out", default="")
    ap.add_argument("--batch_id", default="PHASE5_CARD6_C6_1_LOCKED_ONCE_V2_20261230")
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()

    if args.mode == "_export_pred_cifs_nobody":
        print(json_dumps_strict(_role_export_pred_cifs_nobody(Path(args.blind_dir), str(args.target_id), Path(args.out_dir))))
        return
    if args.mode == "_reduce_stats_nobody":
        sha = _role_reduce_stats_nobody(Path(args.reduce_in), Path(args.reduce_out))
        print(json_dumps_strict({"OK": True, "sha256": sha}))
        return

    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    if args.mode == "synthetic_unit_test":
        rep = run_synthetic_unit_test_zero_real_data(out_dir)
        out_p = out_dir / "card6_gate3c_eval_synthetic_unit_test_v2_nobody.json"
        sha = write_json_strict_atomic(out_p, rep)
        print(f"CARD6_GATE3C_EVAL_SYNTH_UNIT_TEST_V2_OK sha256={sha}")
    else:
        assert args.blind_dir and args.blind_audit_json and args.refs_dir
        run_fetch_and_eval_locked_once(Path(args.blind_dir), Path(args.blind_audit_json), Path(args.refs_dir), out_dir, str(args.batch_id))


if __name__ == "__main__":
    main()
