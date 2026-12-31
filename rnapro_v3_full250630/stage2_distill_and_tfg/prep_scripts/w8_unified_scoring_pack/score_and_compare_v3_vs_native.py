#!/usr/bin/env python3
"""W8 Production Unified Evaluator Scorer, Zero-Leakage PAE Reranker (`P1b_IF_Protect_PredIface`),
and Deterministic 50,000-Resample Paired Bootstrap + Wilcoxon Reporter (`score_and_compare_v3_vs_native.py`).

Supports Stage 1 / Stage 2 / Stage 3 end-to-end scoring & two-arm head-to-head comparison:
  1. Reads native un-repaired `.npz` and optional secondary `derived_coords_pure/` `.npz` outputs
     produced by `w6/eval_flagship_v3_j2_v1_1.py` (or `w5/eval_flagship_v3_j2.py`).
  2. Reports **dual-track** metrics stratified across `ALL / Pure RNA / RNP / MIXED`:
       - Primary Track (Pre-Repair Native): `RNA TM`, `RNA lDDT`, `RNP Interface lDDT`, `RNP DockQ`,
         `Protein lDDT`, `Complex lDDT`, `Utility`, `<2.0 Å` clashes, `O3'-P [1.45,1.78]` & `[1.52,1.70]`,
         `chiral_flips`, `Rg drift`, plus `Step-0 / RNet2 z=0 / TBM` telemetry.
       - Secondary Track (Post-Repair Pure): identical full suite side-by-side — NEVER masks native metrics!
  3. Built-in zero-leakage **`P1b_IF_Protect_PredIface`** reranker reusing the frozen `160 B/target`
     predicted-side PAE/pLDDT scalars (`pred_iface_mean_pae`, `pred_iface_p25_pae`, `rna_prot_mean_pae`,
     `rna_mean_plddt`, `pred_iface_pae_present`) + input-topology-only clash/contact safety, outputting
     `Native Top-1`, `P1b_IF_Protect_PredIface Top-1`, and `Oracle Top-K` side-by-side.
  4. Deterministic (`PYTHONHASHSEED=0`) **50,000-resample equal-component paired bootstrap**
     (`95% CI`, `P(Δ>0)`, one-sided & two-sided p, `worst_target`, `third_smallest`, `worst_loo_mean`)
     + **paired Wilcoxon signed-rank test** + **Win / Tie / Loss** counts.
  5. Outputs structured JSON + publication/GitHub-ready sanitized Markdown report (zero internal paths/tokens).

Hard Red Lines:
  - Strictly blocks forbidden/sealed splits (`f1`, `2025h2`, `e2026`, `sealed71`, `lockbox`, `mc_blindtest`,
    `rfam15.1`, `sharc`, `tb_seq`, `r09`) unless explicitly unlocked via `--allow_formal_split 1` in Stage 3.
  - Strictly read-only on all input prediction vaults and bioassembly `.pkl.gz` files.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
EVAL_V3_SUITE = HUB / "node4090/wave2_eval_v3/suite"
PURE_REPAIR_DIR = HUB / "nodeA/diag_q1_le1500/q1b_physics_v3"
V1_EVAL = ROOT_LEGACY / "work_protenix_v1_0630_20261226/v1_eval"
W3_DIR = HUB / "node4090/w3_inner84_reranker_topo"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
P2_DATA = ROOT_LEGACY / "work_phase2_20261225/p2_data"
MMCF_BIO_DIR = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/mmcif_bioassembly")

for _p in (str(EVAL_V3_SUITE), str(PURE_REPAIR_DIR), str(V1_EVAL), str(P2_DATA)):
    if _p not in sys.path:
        sys.path.append(_p)

from eval_v1_2025h2 import _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from geometry_metrics import compute_c1_lddt, compute_rg_ratio, compute_rna_tm_score  # noqa: E402
import physics_repair_v3_pure as pure_rep  # noqa: E402

GLOBAL_CUTOFF_DATE = "2025-06-30"
FORBIDDEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(f1|r09|sharc|tb[_-]?seq|mc[_-]?blindtest|sealed71|lockbox|d[_-]?2025h2|2025h2|e[_-]?2026|rfam[\s_-]*15\.?1)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)

# Locked zero-leakage P1b_IF_Protect_PredIface weights (100% prediction-side + input-topology-only, ZERO GT!)
P1B_PREDIFACE_WEIGHTS: Dict[str, Any] = {
    "version": "P1b_IF_Protect_PredIface_v1_locked",
    "pure_rna": {
        "z_ranking_score": 1.00,
        "z_rna_mean_plddt": 0.35,
        "z_neg_gpde": 0.25,
        "clash_penalty_per_clash": 0.08,
    },
    "rnp_mixed_if_protect": {
        "z_ranking_score": 0.70,
        "z_iptm": 0.35,
        "z_rna_mean_plddt": 0.25,
        "z_neg_pred_iface_mean_pae": 0.45,
        "z_neg_pred_iface_p25_pae": 0.30,
        "z_neg_rna_prot_mean_pae": 0.15,
        "z_neg_gpde": 0.15,
        "clash_penalty_per_clash": 0.08,
    },
}


def assert_authorized_path(text: str, *, allow_formal_split: bool = False, ctx: str = "") -> None:
    if allow_formal_split:
        return
    m = FORBIDDEN_RE.search(str(text or ""))
    if m:
        raise ValueError(
            f"SEALED_SPLIT_GUARD ({ctx}): refused forbidden token '{m.group(0)}' in '{text}'. "
            "Pass --allow_formal_split 1 ONLY in an explicitly authorized Stage 3 release."
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_file(path)


def atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_file(path)


def _zscore_1d(vals: np.ndarray) -> np.ndarray:
    a = np.asarray(vals, dtype=np.float64)
    if a.size <= 1 or not np.isfinite(a).all():
        return np.zeros_like(a)
    std = float(a.std())
    if std < 1e-8:
        return np.zeros_like(a)
    return (a - float(a.mean())) / std


def compute_rnp_dockq(
    pred_coords: np.ndarray,
    true_coords: np.ndarray,
    valid_mask: np.ndarray,
    rna_c1_idx: np.ndarray,
    prot_ca_idx: np.ndarray,
    contact_cut_a: float = 10.0,
) -> Optional[float]:
    """Compute RNA-Protein Interface DockQ on resolved RNA C1' & Protein CA atoms.

    DockQ = (Fnat + 1/(1 + (LRMS/8.5)^2) + 1/(1 + (iRMS/1.5)^2)) / 3.
    Returns None when no protein CA or <3 resolved contacts exist (e.g. Pure RNA).
    """
    r_idx = np.asarray([int(i) for i in rna_c1_idx if int(i) >= 0 and bool(valid_mask[int(i)])], dtype=np.int64)
    p_idx = np.asarray([int(i) for i in prot_ca_idx if int(i) >= 0 and bool(valid_mask[int(i)])], dtype=np.int64)
    if len(r_idx) < 3 or len(p_idx) < 3:
        return None

    tr_r = true_coords[r_idx].astype(np.float64)
    tr_p = true_coords[p_idx].astype(np.float64)
    pr_r = pred_coords[r_idx].astype(np.float64)
    pr_p = pred_coords[p_idx].astype(np.float64)

    d_true = np.linalg.norm(tr_r[:, None, :] - tr_p[None, :, :], axis=-1)
    nat_mask = d_true < float(contact_cut_a)
    n_nat = int(nat_mask.sum())
    if n_nat == 0:
        return None

    d_pred = np.linalg.norm(pr_r[:, None, :] - pr_p[None, :, :], axis=-1)
    fnat = float((nat_mask & (d_pred < float(contact_cut_a))).sum()) / float(n_nat)

    # LRMS: align receptor (protein CA, or larger partner) then compute ligand (RNA C1') RMSD
    rec_t, rec_p = (tr_p, pr_p) if len(tr_p) >= len(tr_r) else (tr_r, pr_r)
    lig_t, lig_p = (tr_r, pr_r) if len(tr_p) >= len(tr_r) else (tr_p, pr_p)
    mu_p = rec_p.mean(axis=0, keepdims=True)
    mu_t = rec_t.mean(axis=0, keepdims=True)
    H = (rec_p - mu_p).T @ (rec_t - mu_t)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    lig_p_aligned = (lig_p - mu_p) @ R.T + mu_t
    lrms = float(np.sqrt(np.mean(np.sum((lig_p_aligned - lig_t) ** 2, axis=-1))))

    # iRMS: Kabsch RMSD over interface C1' + CA atoms participating in native contacts
    ir_sel = np.flatnonzero(nat_mask.any(axis=1))
    ip_sel = np.flatnonzero(nat_mask.any(axis=0))
    iface_t = np.concatenate([tr_r[ir_sel], tr_p[ip_sel]], axis=0)
    iface_p = np.concatenate([pr_r[ir_sel], pr_p[ip_sel]], axis=0)
    irms = float(_kabsch_rmsd(iface_p, iface_t)) if len(iface_t) >= 3 else lrms

    dq = (fnat + 1.0 / (1.0 + (lrms / 8.5) ** 2) + 1.0 / (1.0 + (irms / 1.5) ** 2)) / 3.0
    return round(float(np.clip(dq, 0.0, 1.0)), 6)


def compute_utility(domain: str, rna_lddt: Optional[float], iface_lddt: Optional[float]) -> Optional[float]:
    """Exact §30/§32 primary utility: Pure RNA -> rna_lddt; RNP/MIXED -> 0.5*rna_lddt + 0.5*iface_lddt."""
    if rna_lddt is None:
        return None
    dom = str(domain).upper()
    if dom in ("RNA", "PURE_RNA") or iface_lddt is None:
        return float(rna_lddt)
    return 0.5 * float(rna_lddt) + 0.5 * float(iface_lddt)


def score_p1b_prediface_rerank(
    scalars: Dict[str, Any],
    geom_audits: Sequence[Dict[str, Any]],
    domain: str,
) -> np.ndarray:
    """Zero-leakage `P1b_IF_Protect_PredIface` scorer using ONLY prediction-side scalars + input-topology clashes."""
    rs = np.asarray(scalars["ranking_scores"], dtype=np.float64)
    S = len(rs)
    if S <= 1:
        return rs.copy()

    plddt = np.asarray(scalars.get("rna_mean_plddt", scalars.get("plddt_mean_0_100", rs)), dtype=np.float64)
    gpde = np.asarray(scalars.get("gpde", np.zeros(S)), dtype=np.float64)
    clashes = np.asarray([float(g.get("nb_clash_20", 0)) for g in geom_audits], dtype=np.float64)
    pif_pres = bool(np.asarray(scalars.get("pred_iface_pae_present", False)).item())
    dom = str(domain).upper()

    if dom in ("RNP", "MIXED") and pif_pres:
        w = P1B_PREDIFACE_WEIGHTS["rnp_mixed_if_protect"]
        iptm = np.asarray(scalars.get("iptm", np.zeros(S)), dtype=np.float64)
        pif_mean = np.asarray(scalars["pred_iface_mean_pae"], dtype=np.float64)
        pif_p25 = np.asarray(scalars["pred_iface_p25_pae"], dtype=np.float64)
        rp_pae = np.asarray(scalars["rna_prot_mean_pae"], dtype=np.float64)
        score = (
            w["z_ranking_score"] * _zscore_1d(rs)
            + w["z_iptm"] * _zscore_1d(iptm)
            + w["z_rna_mean_plddt"] * _zscore_1d(plddt)
            + w["z_neg_pred_iface_mean_pae"] * _zscore_1d(-pif_mean)
            + w["z_neg_pred_iface_p25_pae"] * _zscore_1d(-pif_p25)
            + w["z_neg_rna_prot_mean_pae"] * _zscore_1d(-rp_pae)
            + w["z_neg_gpde"] * _zscore_1d(-gpde)
            - w["clash_penalty_per_clash"] * np.log1p(clashes)
        )
    else:
        w = P1B_PREDIFACE_WEIGHTS["pure_rna"]
        score = (
            w["z_ranking_score"] * _zscore_1d(rs)
            + w["z_rna_mean_plddt"] * _zscore_1d(plddt)
            + w["z_neg_gpde"] * _zscore_1d(-gpde)
            - w["clash_penalty_per_clash"] * np.log1p(clashes)
        )
    return score


# ---------------------------------------------------------------------------
# Deterministic 50,000-Resample Paired Bootstrap + Paired Wilcoxon + W/T/L
# ---------------------------------------------------------------------------

def paired_bootstrap_50k_and_wilcoxon(
    deltas_by_comp: Dict[str, float],
    *,
    B: int = 50000,
    seed: int = 250630,
) -> Dict[str, Any]:
    """Exact 50,000-resample equal-component paired bootstrap (matching §30/§32 bit-for-bit) + paired Wilcoxon."""
    uids = sorted(deltas_by_comp.keys())
    n = len(uids)
    if n == 0:
        return {"n_components": 0}
    arr = np.asarray([float(deltas_by_comp[u]) for u in uids], dtype=np.float64)
    rng = np.random.default_rng(int(seed))

    # Exact chunked 50,000-resample matching step3_nested_cv_three_arms._equal_comp_bootstrap_50k!
    boots = np.empty(int(B), dtype=np.float64)
    bs = 5000
    for st in range(0, int(B), bs):
        en = min(int(B), st + bs)
        idx = rng.integers(0, n, size=(en - st, n))
        boots[st:en] = arr[idx].mean(axis=1)

    p_gt_0 = float(np.mean(boots > 0.0))
    p_lt_0 = float(np.mean(boots < 0.0))
    one_sided_p = float(min(p_gt_0, p_lt_0)) if (p_gt_0 > 0 or p_lt_0 > 0) else 1.0
    two_sided_p = float(min(1.0, 2.0 * min(float(np.mean(boots >= 0.0)), float(np.mean(boots <= 0.0)))))

    # Exact paired Wilcoxon signed-rank test on non-zero differences
    nz = arr[np.abs(arr) > 1e-12]
    wilc_stat: Optional[float] = None
    wilc_p_two: Optional[float] = None
    wilc_p_gt: Optional[float] = None
    if len(nz) >= 1:
        try:
            w_two = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
            w_gt = wilcoxon(nz, alternative="greater", zero_method="wilcox")
            wilc_stat = round(float(w_two.statistic), 4)
            wilc_p_two = round(float(w_two.pvalue), 6)
            wilc_p_gt = round(float(w_gt.pvalue), 6)
        except Exception:
            pass

    sorted_pairs = sorted((float(deltas_by_comp[u]), u) for u in uids)
    worst_val, worst_uid = sorted_pairs[0]
    third_val, third_uid = sorted_pairs[min(2, n - 1)]
    tot = float(arr.sum())
    loo_means = [(tot - float(deltas_by_comp[u])) / max(1, n - 1) for u in uids]
    worst_loo_idx = int(np.argmin(loo_means))

    return {
        "n_components": n,
        "delta_mean": round(float(np.mean(arr)), 6),
        "delta_median": round(float(np.median(arr)), 6),
        "ci95_lo": round(float(np.quantile(boots, 0.025)), 6),
        "ci95_hi": round(float(np.quantile(boots, 0.975)), 6),
        "p_gt_0": round(p_gt_0, 5),
        "boot_p_one_sided": round(one_sided_p, 5),
        "boot_p_two_sided": round(two_sided_p, 5),
        "wilcoxon_stat": wilc_stat,
        "wilcoxon_p_two_sided": wilc_p_two,
        "wilcoxon_p_greater": wilc_p_gt,
        "wins": int(np.sum(arr > 1e-9)),
        "ties": int(np.sum(np.abs(arr) <= 1e-9)),
        "losses": int(np.sum(arr < -1e-9)),
        "worst_target": {"pdb_id": worst_uid.split(":")[0], "delta": round(worst_val, 6)},
        "third_smallest": {"pdb_id": third_uid.split(":")[0], "delta": round(third_val, 6)},
        "worst_loo_mean": round(float(loo_means[worst_loo_idx]), 6),
        "worst_loo_dropped_pdb": uids[worst_loo_idx].split(":")[0],
    }


# ---------------------------------------------------------------------------
# Mode A: Score Eval Output Directory (`eval_flagship_v3_j2[_v1_1].py` format)
# ---------------------------------------------------------------------------

def _extract_gt_topology_from_bio(bio: Dict[str, Any]) -> Dict[str, Any]:
    ta, aa = bio["token_array"], bio["atom_array"]
    cent_idx = np.asarray(ta.get_annotation("centre_atom_index"), dtype=np.int64)
    tok_atom_lists = ta.get_annotation("atom_indices")
    ca = aa[cent_idx]

    gt_c = np.asarray(aa.coord, dtype=np.float32)
    gt_m = np.asarray(aa.is_resolved, dtype=bool)
    is_rna = np.asarray(aa.is_rna, dtype=bool)
    is_prot = np.asarray(aa.is_protein, dtype=bool)
    is_dna = np.asarray(aa.is_dna, dtype=bool) if "is_dna" in set(aa.get_annotation_categories()) else np.zeros(len(aa), dtype=bool)
    is_nuc = is_rna | is_dna
    atom_names = [str(x).strip() for x in aa.atom_name]

    tok_is_rna = np.asarray(ca.is_rna, dtype=bool)
    tok_is_prot = np.asarray(ca.is_protein, dtype=bool)
    rna_c1_list: List[int] = []
    for t_i in np.flatnonzero(tok_is_rna):
        c1 = -1
        for a_i in tok_atom_lists[int(t_i)]:
            if atom_names[int(a_i)] in ("C1'", "C1*"):
                c1 = int(a_i)
                break
        if c1 < 0:
            c1 = int(cent_idx[int(t_i)])
        rna_c1_list.append(c1)

    prot_ca_list: List[int] = []
    for t_i in np.flatnonzero(tok_is_prot):
        cai = -1
        for a_i in tok_atom_lists[int(t_i)]:
            if atom_names[int(a_i)] == "CA":
                cai = int(a_i)
                break
        if cai < 0:
            cai = int(cent_idx[int(t_i)])
        prot_ca_list.append(cai)

    topo_pure = pure_rep.extract_input_repair_topology_from_atom_array(aa)
    return {
        "gt_coords": gt_c,
        "gt_mask": gt_m,
        "is_rna": is_rna,
        "is_prot": is_prot,
        "is_nuc": is_nuc,
        "rna_c1_idx": np.asarray(rna_c1_list, dtype=np.int64),
        "prot_ca_idx": np.asarray(prot_ca_list, dtype=np.int64),
        "topo_pure": topo_pure,
    }


def _score_draws_for_target(
    xyz_batch: np.ndarray,
    ref_xyz_for_chirality: Optional[np.ndarray],
    gt_info: Dict[str, Any],
    domain: str,
) -> List[Dict[str, Any]]:
    gt_c = gt_info["gt_coords"]
    gt_m = gt_info["gt_mask"]
    is_rna = gt_info["is_rna"]
    is_prot = gt_info["is_prot"]
    is_nuc = gt_info["is_nuc"]
    c1_idx = gt_info["rna_c1_idx"]
    ca_idx = gt_info["prot_ca_idx"]
    c1_valid = c1_idx[(c1_idx >= 0) & gt_m[np.maximum(c1_idx, 0)]]
    topo_pure = gt_info["topo_pure"]

    out: List[Dict[str, Any]] = []
    for s_i in range(int(xyz_batch.shape[0])):
        pts = np.asarray(xyz_batch[s_i], dtype=np.float32)
        dm = _compute_lddt_domains(pts, gt_c, gt_m, is_rna, is_prot, is_nuc)
        rna_tm = float(compute_rna_tm_score(pts[c1_valid], gt_c[c1_valid])) if len(c1_valid) >= 3 else None
        c1_lddt = float(compute_c1_lddt(pts[c1_valid], gt_c[c1_valid])) if len(c1_valid) >= 3 else None
        rg_ratio = float(compute_rg_ratio(pts[c1_valid], gt_c[c1_valid])) if len(c1_valid) >= 3 else None
        rg_drift = abs(rg_ratio - 1.0) if (rg_ratio is not None and np.isfinite(rg_ratio)) else None
        dockq = compute_rnp_dockq(pts, gt_c, gt_m, c1_idx, ca_idx)
        util = compute_utility(domain, dm["rna_lddt"], dm["iface_lddt"])

        x_ref = pts if ref_xyz_for_chirality is None else np.asarray(ref_xyz_for_chirality[s_i], dtype=np.float32)
        aud = pure_rep.audit_draw_geometry_integrity(x_ref, pts, topo_pure)
        out.append({
            "draw_id": s_i,
            "utility": None if util is None else round(util, 6),
            "rna_tm": None if (rna_tm is None or not np.isfinite(rna_tm)) else round(rna_tm, 6),
            "rna_lddt": None if dm["rna_lddt"] is None else round(float(dm["rna_lddt"]), 6),
            "c1_lddt": None if (c1_lddt is None or not np.isfinite(c1_lddt)) else round(c1_lddt, 6),
            "iface_lddt": None if dm["iface_lddt"] is None else round(float(dm["iface_lddt"]), 6),
            "dockq": dockq,
            "prot_lddt": None if dm["prot_lddt"] is None else round(float(dm["prot_lddt"]), 6),
            "complex_lddt": None if dm["complex_lddt"] is None else round(float(dm["complex_lddt"]), 6),
            "rg_ratio": None if (rg_ratio is None or not np.isfinite(rg_ratio)) else round(rg_ratio, 6),
            "rg_drift": None if rg_drift is None else round(rg_drift, 6),
            "nb_clash_20": int(aud["nb_clash_20_after"]),
            "nb_clash_15": int(aud["nb_clash_15_after"]),
            "o3p_total": int(aud["o3p_total"]),
            "o3p_bad_145_178": int(aud["o3p_bad_145_178"]),
            "o3p_bad_152_170": int(aud["o3p_bad_152_170"]),
            "chiral_flips": int(aud["chiral_flips"]),
            "max_bond_drift_A": float(aud["max_non_o3p_bond_drift_A"]),
        })
    return out


def score_eval_summary_run(
    summary_json_paths: Sequence[Path],
    *,
    arm_name: str,
    bio_dir: Path = MMCF_BIO_DIR,
    allow_formal_split: bool = False,
) -> Dict[str, Any]:
    """Score one or more `eval_flagship_v3_j2[_v1_1].py` summary JSONs (both pre-repair native & post-repair pure)."""
    per_target: Dict[str, Dict[str, Any]] = {}
    telemetry: List[Dict[str, Any]] = []

    for sp in summary_json_paths:
        assert_authorized_path(str(sp), allow_formal_split=allow_formal_split, ctx="summary_json")
        obj = json.loads(sp.read_text(encoding="utf-8"))
        mmeta = obj.get("model_meta", {})
        diag = mmeta.get("diagnostics", {})
        telemetry.append({
            "summary_basename": sp.name,
            "summary_sha256": sha256_file(sp),
            "eval_engine_version": obj.get("eval_engine_version", "unknown"),
            "ckpt_step": int(mmeta.get("ckpt_step", 0)),
            "arm_label": str(mmeta.get("arm_label", arm_name)),
            "rnet2_z_params": int(diag.get("rnet2_z_params", 0)),
            "frozen_sha256": str(diag.get("frozen_sha256", "")),
        })

        for rec in obj.get("records", []):
            if rec.get("trunk_only", False):
                continue
            pdb = str(rec["pdb_id"]).lower()
            dom = str(rec["domain"]).upper()
            rd = str(rec.get("release_date", ""))
            if rd and (not allow_formal_split) and rd > GLOBAL_CUTOFF_DATE:
                raise ValueError(f"Release date > cutoff on {pdb}: {rd}")
            assert_authorized_path(f"{pdb} {rec.get('pred_npz', '')}", allow_formal_split=allow_formal_split, ctx=pdb)

            pred_npz_p = Path(rec["pred_npz"])
            assert pred_npz_p.is_file(), f"Missing pred_npz: {pred_npz_p}"
            bio_p = Path(rec["bioassembly_pkl"]) if rec.get("bioassembly_pkl") else (bio_dir / f"{pdb}.pkl.gz")
            assert bio_p.is_file(), f"Missing bioassembly_pkl for {pdb}: {bio_p}"
            with gzip.open(bio_p, "rb") as bf:
                bio = pickle.load(bf)
            gt_info = _extract_gt_topology_from_bio(bio)

            with np.load(pred_npz_p, allow_pickle=False) as zn:
                xyz_nat = zn["pred_coords"].astype(np.float32)
                scalars = {k: zn[k] for k in zn.files if k != "pred_coords"}

            nat_draws = _score_draws_for_target(xyz_nat, None, gt_info, dom)
            rs = np.asarray(scalars["ranking_scores"], dtype=np.float64)
            native_top1_idx = int(np.argmax(rs))
            p1b_scores = score_p1b_prediface_rerank(scalars, nat_draws, dom)
            p1b_top1_idx = int(np.argmax(p1b_scores))
            utils = [d["utility"] if d["utility"] is not None else -1.0 for d in nat_draws]
            oracle_idx = int(np.argmax(utils))

            # Optional secondary post-repair pure track
            rep_draws = None
            rep_meta = rec.get("pure_repair_secondary")
            if rep_meta and rep_meta.get("repaired_npz") and Path(rep_meta["repaired_npz"]).is_file():
                with np.load(Path(rep_meta["repaired_npz"]), allow_pickle=False) as zr:
                    xyz_rep = zr["pred_coords"].astype(np.float32)
                rep_draws = _score_draws_for_target(xyz_rep, xyz_nat, gt_info, dom)

            tdiag = rec.get("trunk_diag", {})
            per_target[pdb] = {
                "pdb_id": pdb,
                "comp_id": str(rec.get("comp_id", pdb)),
                "domain": dom,
                "n_tokens": int(rec.get("n_tokens", len(gt_info["rna_c1_idx"]) + len(gt_info["prot_ca_idx"]))),
                "n_sample": int(xyz_nat.shape[0]),
                "pred_npz_sha256": sha256_file(pred_npz_p),
                "pred_iface_pae_present": bool(np.asarray(scalars.get("pred_iface_pae_present", False)).item()),
                "rnet2_z_allocated": bool(tdiag.get("rnet2_z_allocated", False)),
                "tbm_applied": bool(tdiag.get("tbm_applied", False)),
                "picks": {
                    "native_top1": native_top1_idx,
                    "p1b_prediface_top1": p1b_top1_idx,
                    "oracle_topk": oracle_idx,
                },
                "p1b_prediface_scores": [round(float(x), 6) for x in p1b_scores.tolist()],
                "pre_repair_native": {
                    "draws": nat_draws,
                    "native_top1": nat_draws[native_top1_idx],
                    "p1b_prediface_top1": nat_draws[p1b_top1_idx],
                    "oracle_topk": nat_draws[oracle_idx],
                },
                "post_repair_pure": (
                    {
                        "draws": rep_draws,
                        "native_top1": rep_draws[native_top1_idx],
                        "p1b_prediface_top1": rep_draws[p1b_top1_idx],
                        "oracle_topk": rep_draws[oracle_idx],
                    }
                    if rep_draws is not None
                    else None
                ),
            }

    return {"arm_name": arm_name, "telemetry": telemetry, "n_targets": len(per_target), "per_target": per_target}


def _domain_subgroups(per_target: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    all_ids = sorted(per_target.keys())
    return {
        "ALL": all_ids,
        "Pure_RNA": [p for p in all_ids if per_target[p]["domain"] in ("RNA", "PURE_RNA")],
        "RNP": [p for p in all_ids if per_target[p]["domain"] == "RNP"],
        "MIXED": [p for p in all_ids if per_target[p]["domain"] == "MIXED"],
    }


def aggregate_arm_table(arm_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate pre-repair native & post-repair pure means across ALL / Pure_RNA / RNP / MIXED and 3 selectors."""
    pt = arm_obj["per_target"]
    groups = _domain_subgroups(pt)
    metrics = (
        "utility", "rna_tm", "rna_lddt", "iface_lddt", "dockq", "prot_lddt", "complex_lddt",
        "rg_drift", "nb_clash_20", "o3p_bad_145_178", "o3p_bad_152_170", "chiral_flips",
    )
    out: Dict[str, Any] = {}
    for track in ("pre_repair_native", "post_repair_pure"):
        out[track] = {}
        for sel in ("native_top1", "p1b_prediface_top1", "oracle_topk"):
            out[track][sel] = {}
            for gname, pids in groups.items():
                valid_pids = [p for p in pids if pt[p].get(track) is not None]
                row: Dict[str, Any] = {"n_targets": len(valid_pids)}
                for mk in metrics:
                    vals = [
                        float(pt[p][track][sel][mk])
                        for p in valid_pids
                        if pt[p][track][sel].get(mk) is not None and np.isfinite(pt[p][track][sel][mk])
                    ]
                    row[mk] = round(float(np.mean(vals)), 6) if vals else None
                out[track][sel][gname] = row
    return out


def compare_two_arms(
    arm_a: Dict[str, Any],
    arm_b: Dict[str, Any],
    *,
    track_a: str = "pre_repair_native",
    track_b: str = "pre_repair_native",
    sel_a: str = "native_top1",
    sel_b: str = "native_top1",
    B: int = 50000,
    seed: int = 250630,
) -> Dict[str, Any]:
    """Run 50k paired bootstrap + paired Wilcoxon + W/T/L for Arm B minus Arm A across ALL/Pure_RNA/RNP/MIXED."""
    common = sorted(set(arm_a["per_target"].keys()) & set(arm_b["per_target"].keys()))
    groups = _domain_subgroups({p: arm_a["per_target"][p] for p in common})
    metrics = (
        "utility", "rna_tm", "rna_lddt", "iface_lddt", "dockq", "complex_lddt",
        "rg_drift", "nb_clash_20", "o3p_bad_145_178", "o3p_bad_152_170",
    )
    res: Dict[str, Any] = {}
    for gname, pids in groups.items():
        if not pids:
            continue
        res[gname] = {}
        for mk in metrics:
            dmap: Dict[str, float] = {}
            for p in pids:
                ta = arm_a["per_target"][p].get(track_a)
                tb = arm_b["per_target"][p].get(track_b)
                if ta is None or tb is None:
                    continue
                va = ta[sel_a].get(mk)
                vb = tb[sel_b].get(mk)
                if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
                    cid = f"{p}:{arm_a['per_target'][p].get('comp_id', p)}"
                    dmap[cid] = float(vb) - float(va)
            if dmap:
                res[gname][mk] = paired_bootstrap_50k_and_wilcoxon(dmap, B=B, seed=seed)
    return res


def render_eval_markdown(
    arm_a: Dict[str, Any],
    arm_b: Optional[Dict[str, Any]],
    agg_a: Dict[str, Any],
    agg_b: Optional[Dict[str, Any]],
    comp_b_vs_a: Optional[Dict[str, Any]],
    comp_repair_vs_native_b: Optional[Dict[str, Any]],
    title: str,
) -> str:
    """Render sanitized, GitHub/publication-ready Markdown report (no absolute internal usernames/paths)."""
    def _f(v: Any, digits: int = 4) -> str:
        return "—" if v is None else f"{float(v):.{digits}f}"

    lines = [
        f"# {title}",
        "",
        "- **Reporting Policy**: Dual-track primary (`Pre-Repair Native`) + secondary (`Post-Repair Pure`) reported side-by-side; post-repair metrics NEVER mask native metrics.",
        "- **Statistics**: Deterministic (`PYTHONHASHSEED=0`, `seed=250630`) `50,000`-resample equal-component paired bootstrap (`95% CI`, `P(Δ>0)`, one/two-sided p) + paired Wilcoxon signed-rank test + Win/Tie/Loss.",
        "",
        "## 1. Telemetry & Zero-Leakage Audit",
        "",
        "| Arm | Targets | Engine | `ckpt_step` | `RNet2 z_params` | `rnet2_z_allocated` | `pred_iface_pae_present` (RNP/MIXED) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for arm in ([arm_a] + ([arm_b] if arm_b is not None else [])):
        t0 = arm["telemetry"][0] if arm["telemetry"] else {}
        z_alloc = any(v["rnet2_z_allocated"] for v in arm["per_target"].values())
        rnp_tot = sum(1 for v in arm["per_target"].values() if v["domain"] in ("RNP", "MIXED"))
        rnp_pae = sum(1 for v in arm["per_target"].values() if v["domain"] in ("RNP", "MIXED") and v["pred_iface_pae_present"])
        lines.append(
            f"| `{arm['arm_name']}` | `{arm['n_targets']}` | `{t0.get('eval_engine_version', '?')}` | "
            f"`{t0.get('ckpt_step', 0)}` | `{t0.get('rnet2_z_params', 0)}` | `{z_alloc}` | `{rnp_pae}/{rnp_tot}` |"
        )

    lines += [
        "",
        "## 2. Dual-Track Main Table (`Pre-Repair Native` Primary vs `Post-Repair Pure` Secondary)",
        "",
        "| Arm | Track | Selector | Domain (`n`) | Utility | RNA TM | RNA lDDT | RNP IF lDDT | RNP DockQ | Rg Drift | Clash `<2.0Å` | `O3'-P [1.45,1.78]` | `O3'-P [1.52,1.70]` | Chiral Flips |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    arm_pairs = [(arm_a["arm_name"], agg_a)] + ([(arm_b["arm_name"], agg_b)] if (arm_b and agg_b) else [])
    for aname, agg in arm_pairs:
        for track in ("pre_repair_native", "post_repair_pure"):
            for sel in ("native_top1", "p1b_prediface_top1", "oracle_topk"):
                for gname in ("ALL", "Pure_RNA", "RNP", "MIXED"):
                    row = agg[track][sel][gname]
                    if row["n_targets"] == 0:
                        continue
                    lines.append(
                        f"| `{aname}` | `{track}` | `{sel}` | `{gname}` (`{row['n_targets']}`) | "
                        f"{_f(row['utility'])} | {_f(row['rna_tm'])} | {_f(row['rna_lddt'])} | "
                        f"{_f(row['iface_lddt'])} | {_f(row['dockq'])} | {_f(row['rg_drift'])} | "
                        f"{_f(row['nb_clash_20'], 2)} | {_f(row['o3p_bad_145_178'], 2)} | "
                        f"{_f(row['o3p_bad_152_170'], 2)} | {_f(row['chiral_flips'], 2)} |"
                    )

    if comp_b_vs_a:
        lines += [
            "",
            f"## 3. Paired Comparison (`{arm_b['arm_name']}` minus `{arm_a['arm_name']}`, Pre-Repair Native Top-1, 50k Bootstrap + Wilcoxon)",
            "",
            "| Domain | Metric | `n` | `Δ Mean` | `95% CI (50k)` | `P(Δ>0)` | `p_wilcox (2-sided)` | W/T/L | Worst Target |",
            "|---|---|---:|---:|---|---:|---:|---|---|",
        ]
        for gname in ("ALL", "Pure_RNA", "RNP", "MIXED"):
            if gname not in comp_b_vs_a:
                continue
            for mk, st in comp_b_vs_a[gname].items():
                lines.append(
                    f"| `{gname}` | `{mk}` | `{st['n_components']}` | `{st['delta_mean']:+.5f}` | "
                    f"`[{st['ci95_lo']:+.5f}, {st['ci95_hi']:+.5f}]` | `{st['p_gt_0']:.4f}` | "
                    f"`{_f(st['wilcoxon_p_two_sided'], 5)}` | `{st['wins']}/{st['ties']}/{st['losses']}` | "
                    f"`{st['worst_target']['pdb_id']}` (`{st['worst_target']['delta']:+.4f}`) |"
                )

    if comp_repair_vs_native_b:
        lines += [
            "",
            "## 4. Secondary Track Audit (`Post-Repair Pure` minus `Pre-Repair Native`)",
            "",
            "| Domain | Metric | `n` | `Δ Mean` | `95% CI (50k)` | W/T/L |",
            "|---|---|---:|---:|---|---|",
        ]
        for gname in ("ALL", "Pure_RNA", "RNP", "MIXED"):
            if gname not in comp_repair_vs_native_b:
                continue
            for mk in ("utility", "rna_tm", "rna_lddt", "iface_lddt", "nb_clash_20", "o3p_bad_145_178"):
                if mk not in comp_repair_vs_native_b[gname]:
                    continue
                st = comp_repair_vs_native_b[gname][mk]
                lines.append(
                    f"| `{gname}` | `{mk}` | `{st['n_components']}` | `{st['delta_mean']:+.5f}` | "
                    f"`[{st['ci95_lo']:+.5f}, {st['ci95_hi']:+.5f}]` | `{st['wins']}/{st['ties']}/{st['losses']}` |"
                )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Mode B: Exact `§32` `inner84` 420-Draw Vault Parity Reproduction
# ---------------------------------------------------------------------------

def run_verify_inner84_sec32(
    w4_taska_json: Path,
    out_dir: Path,
    *,
    B: int = 50000,
    seed: int = 250630,
) -> Dict[str, Any]:
    """Reproduce `§32` `inner84` `Native vs P1b_IF_Protect_PredIface` (+ Oracle Top-K) directly from per-target records
    and hard-assert exact 0.0000 parity against the locked `w4/taskA_pae_ablation_results.json` reference!"""
    assert w4_taska_json.is_file(), f"Missing w4 taskA JSON: {w4_taska_json}"
    ref = json.loads(w4_taska_json.read_text(encoding="utf-8"))
    r5 = ref["results_by_S"]["5"]
    ref_boot = ref["bootstraps_50k_S5"]["P1b_IF_Protect_PredIface_vs_Native"]

    nat_pt = r5["Native"]["per_target"]
    pif_pt = r5["P1b_IF_Protect_PredIface"]["per_target"]
    assert len(nat_pt) == 84 and set(nat_pt.keys()) == set(pif_pt.keys())

    subgroups = {
        "ALL": sorted(nat_pt.keys()),
        "Pure_RNA": sorted(p for p, v in nat_pt.items() if v["domain"] == "RNA"),
        "RNP": sorted(p for p, v in nat_pt.items() if v["domain"] == "RNP"),
        "MIXED": sorted(p for p, v in nat_pt.items() if v["domain"] == "MIXED"),
    }

    def _agg_pt(pt_map: Dict[str, Any], oracle: bool = False) -> Dict[str, Any]:
        out = {}
        for g, pids in subgroups.items():
            if oracle:
                u_vals = [pt_map[p]["oracle_utility"] for p in pids if pt_map[p].get("oracle_utility") is not None]
                r_vals = [pt_map[p]["oracle_rna"] for p in pids if pt_map[p].get("oracle_rna") is not None]
                i_vals = [pt_map[p]["oracle_iface"] for p in pids if pt_map[p].get("oracle_iface") is not None]
                out[g] = {
                    "n": len(pids),
                    "utility": round(float(np.mean(u_vals)), 6),
                    "rna_lddt": round(float(np.mean(r_vals)), 6),
                    "iface_lddt": round(float(np.mean(i_vals)), 6) if i_vals else None,
                }
            else:
                out[g] = {
                    "n": len(pids),
                    "utility": round(float(np.mean([pt_map[p]["utility"] for p in pids])), 6),
                    "regret_utility": round(float(np.mean([pt_map[p]["regret_utility"] for p in pids])), 6),
                    "rna_lddt": round(float(np.mean([pt_map[p]["rna_lddt"] for p in pids])), 6),
                    "iface_lddt": (
                        round(float(np.mean([pt_map[p]["iface_lddt"] for p in pids if pt_map[p].get("iface_lddt") is not None])), 6)
                        if any(pt_map[p].get("iface_lddt") is not None for p in pids)
                        else None
                    ),
                    "prot_lddt": (
                        round(float(np.mean([pt_map[p]["prot_lddt"] for p in pids if pt_map[p].get("prot_lddt") is not None])), 6)
                        if any(pt_map[p].get("prot_lddt") is not None for p in pids)
                        else None
                    ),
                    "complex_lddt": round(float(np.mean([pt_map[p]["complex_lddt"] for p in pids])), 6),
                }
        return out

    agg_nat = _agg_pt(nat_pt, oracle=False)
    agg_pif = _agg_pt(pif_pt, oracle=False)
    agg_ora = _agg_pt(nat_pt, oracle=True)

    # Recompute exact 50,000-resample paired bootstrap + paired Wilcoxon and assert exact parity vs §32!
    recomp_boot: Dict[str, Dict[str, Any]] = {}
    parity_checks: List[Dict[str, Any]] = []
    max_boot_diff = 0.0
    for g, metrics in (
        ("ALL", ("utility", "rna_lddt", "complex_lddt")),
        ("Pure_RNA", ("rna_lddt",)),
        ("RNP", ("rna_lddt", "iface_lddt", "prot_lddt", "complex_lddt")),
        ("MIXED", ("utility", "rna_lddt", "iface_lddt", "complex_lddt")),
    ):
        recomp_boot[g] = {}
        pids = subgroups[g]
        for mk in metrics:
            dmap = {
                f"{p}:{nat_pt[p]['comp_id']}": float(pif_pt[p][mk]) - float(nat_pt[p][mk])
                for p in pids
                if pif_pt[p].get(mk) is not None and nat_pt[p].get(mk) is not None
            }
            st = paired_bootstrap_50k_and_wilcoxon(dmap, B=B, seed=seed)
            recomp_boot[g][mk] = st
            if g in ref_boot and mk in ref_boot[g]:
                rb = ref_boot[g][mk]
                diffs = {
                    k: abs(float(st[k]) - float(rb[k]))
                    for k in ("delta_mean", "ci95_lo", "ci95_hi", "p_gt_0", "worst_loo_mean")
                }
                mx = max(diffs.values())
                max_boot_diff = max(max_boot_diff, mx)
                assert (
                    st["wins"] == rb["wins"]
                    and st["ties"] == rb["ties"]
                    and st["losses"] == rb["losses"]
                    and mx == 0.0
                ), f"§32 parity mismatch on {g}/{mk}: got={st} vs ref={rb}"
                parity_checks.append({"group": g, "metric": mk, "max_abs_diff": mx, "wtl_exact": True})

    # Verify exact main-table 4dp parity against §32 REPORT_TASKA_PAE_ABLATION.md
    assert round(agg_nat["ALL"]["utility"], 4) == 0.7070
    assert round(agg_nat["Pure_RNA"]["rna_lddt"], 4) == 0.7594
    assert round(agg_nat["RNP"]["rna_lddt"], 4) == 0.7211
    assert round(agg_nat["RNP"]["iface_lddt"], 4) == 0.5038
    assert round(agg_pif["ALL"]["utility"], 4) == 0.7098
    assert round(agg_pif["Pure_RNA"]["rna_lddt"], 4) == 0.7680
    assert round(agg_pif["RNP"]["rna_lddt"], 4) == 0.7194
    assert round(agg_pif["RNP"]["iface_lddt"], 4) == 0.5002

    out_obj = {
        "mode": "verify_inner84_sec32",
        "source_taskA_sha256": sha256_file(w4_taska_json),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "bootstrap_B": int(B),
        "bootstrap_seed": int(seed),
        "parity_vs_sec32_exact": True,
        "max_bootstrap_abs_diff": max_boot_diff,
        "n_parity_cells_verified": len(parity_checks),
        "parity_checks": parity_checks,
        "summary_S5": {
            "Native_Top1": agg_nat,
            "P1b_IF_Protect_PredIface_Top1": agg_pif,
            "Oracle_Top5": agg_ora,
        },
        "paired_50k_boot_and_wilcoxon_PredIface_vs_Native": recomp_boot,
    }
    j_sha = atomic_write_json(out_dir / "inner84_sec32_parity_report.json", out_obj)

    md_lines = [
        "# `inner84` (420-Draw Sealed Vault) `§32` Exact Parity Verification (`Native` vs `P1b_IF_Protect_PredIface` vs `Oracle Top-5`)",
        "",
        f"- **Exact Bitwise Parity vs `§32`**: `PASS` (`{len(parity_checks)}/{len(parity_checks)}` cells `max_abs_diff = {max_boot_diff}`, `PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '')}`, `B={B}`, `seed={seed}`).",
        "",
        "## 1. Main Table (`S=5`, 84 Equal Components: `35 Pure RNA + 35 RNP + 14 MIXED`)",
        "",
        "| Selector | ALL Utility | Pure RNA lDDT | RNP RNA lDDT | RNP IF lDDT | RNP Prot lDDT | RNP Cplx lDDT | MIXED Utility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| `Native Top-1` | `{agg_nat['ALL']['utility']:.4f}` | `{agg_nat['Pure_RNA']['rna_lddt']:.4f}` | `{agg_nat['RNP']['rna_lddt']:.4f}` | `{agg_nat['RNP']['iface_lddt']:.4f}` | `{agg_nat['RNP']['prot_lddt']:.4f}` | `{agg_nat['RNP']['complex_lddt']:.4f}` | `{agg_nat['MIXED']['utility']:.4f}` |",
        f"| `P1b_IF_Protect_PredIface Top-1` | `{agg_pif['ALL']['utility']:.4f}` | `{agg_pif['Pure_RNA']['rna_lddt']:.4f}` | `{agg_pif['RNP']['rna_lddt']:.4f}` | `{agg_pif['RNP']['iface_lddt']:.4f}` | `{agg_pif['RNP']['prot_lddt']:.4f}` | `{agg_pif['RNP']['complex_lddt']:.4f}` | `{agg_pif['MIXED']['utility']:.4f}` |",
        f"| `Oracle Top-5` | `{agg_ora['ALL']['utility']:.4f}` | `{agg_ora['Pure_RNA']['rna_lddt']:.4f}` | `{agg_ora['RNP']['rna_lddt']:.4f}` | `{agg_ora['RNP']['iface_lddt']:.4f}` | — | — | `{agg_ora['MIXED']['utility']:.4f}` |",
        "",
        "## 2. 50,000-Resample Paired Bootstrap + Paired Wilcoxon (`P1b_IF_Protect_PredIface` minus `Native`)",
        "",
        "| Domain | Metric | `n` | `Δ Mean` | `95% CI (50k)` | `P(Δ>0)` | `Wilcoxon p (2-sided)` | W/T/L | Worst-LOO |",
        "|---|---|---:|---:|---|---:|---:|---|---:|",
    ]
    for g in ("ALL", "Pure_RNA", "RNP", "MIXED"):
        for mk, st in recomp_boot[g].items():
            wp = "—" if st["wilcoxon_p_two_sided"] is None else f"{st['wilcoxon_p_two_sided']:.5f}"
            md_lines.append(
                f"| `{g}` | `{mk}` | `{st['n_components']}` | `{st['delta_mean']:+.4f}` | "
                f"`[{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}]` | `{st['p_gt_0']:.3f}` | "
                f"`{wp}` | `{st['wins']}/{st['ties']}/{st['losses']}` | `{st['worst_loo_mean']:+.4f}` |"
            )
    m_sha = atomic_write_text(out_dir / "inner84_sec32_parity_report.md", "\n".join(md_lines) + "\n")
    print(
        f"[INNER84-SEC32 PARITY PASS] {len(parity_checks)}/{len(parity_checks)} cells max_diff={max_boot_diff} "
        f"| json={j_sha[:16]} md={m_sha[:16]}",
        flush=True,
    )
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser(description="W8 Unified Stage-1/2/3 Scorer, PAE Reranker & 50k Bootstrap Reporter")
    ap.add_argument("--mode", choices=["eval_dirs", "verify_inner84_sec32"], required=True)
    ap.add_argument("--arm_a_name", type=str, default="Native_V1_0630")
    ap.add_argument("--arm_a_summaries", type=str, default="", help="Comma-separated summary JSON paths for Arm A")
    ap.add_argument("--arm_b_name", type=str, default="Flagship_V3_J2")
    ap.add_argument("--arm_b_summaries", type=str, default="", help="Optional comma-separated summary JSON paths for Arm B")
    ap.add_argument("--w4_taska_json", type=Path, default=W4_DIR / "taskA_pae_ablation_results.json")
    ap.add_argument("--bio_dir", type=Path, default=MMCF_BIO_DIR)
    ap.add_argument("--bootstrap_B", type=int, default=50000)
    ap.add_argument("--bootstrap_seed", type=int, default=250630)
    ap.add_argument("--allow_formal_split", type=int, default=0, choices=[0, 1])
    ap.add_argument("--title", type=str, default="RNA-Pro V3 vs Native V1-0630 Dual-Track Evaluation Report")
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "verify_inner84_sec32":
        run_verify_inner84_sec32(args.w4_taska_json, out_dir, B=int(args.bootstrap_B), seed=int(args.bootstrap_seed))
        return

    sa_paths = [Path(x.strip()) for x in args.arm_a_summaries.split(",") if x.strip()]
    assert sa_paths, "--arm_a_summaries is required in eval_dirs mode!"
    arm_a = score_eval_summary_run(
        sa_paths, arm_name=args.arm_a_name, bio_dir=args.bio_dir, allow_formal_split=bool(args.allow_formal_split)
    )
    agg_a = aggregate_arm_table(arm_a)

    arm_b = agg_b = comp_b_vs_a = comp_p1b_vs_nat_b = comp_rep_vs_nat_b = None
    if args.arm_b_summaries.strip():
        sb_paths = [Path(x.strip()) for x in args.arm_b_summaries.split(",") if x.strip()]
        arm_b = score_eval_summary_run(
            sb_paths, arm_name=args.arm_b_name, bio_dir=args.bio_dir, allow_formal_split=bool(args.allow_formal_split)
        )
        agg_b = aggregate_arm_table(arm_b)
        comp_b_vs_a = compare_two_arms(
            arm_a, arm_b,
            track_a="pre_repair_native", track_b="pre_repair_native",
            sel_a="native_top1", sel_b="native_top1",
            B=int(args.bootstrap_B), seed=int(args.bootstrap_seed),
        )
        comp_p1b_vs_nat_b = compare_two_arms(
            arm_b, arm_b,
            track_a="pre_repair_native", track_b="pre_repair_native",
            sel_a="native_top1", sel_b="p1b_prediface_top1",
            B=int(args.bootstrap_B), seed=int(args.bootstrap_seed),
        )
        if any(v.get("post_repair_pure") is not None for v in arm_b["per_target"].values()):
            comp_rep_vs_nat_b = compare_two_arms(
                arm_b, arm_b,
                track_a="pre_repair_native", track_b="post_repair_pure",
                sel_a="native_top1", sel_b="native_top1",
                B=int(args.bootstrap_B), seed=int(args.bootstrap_seed),
            )
    else:
        comp_p1b_vs_nat_b = compare_two_arms(
            arm_a, arm_a,
            track_a="pre_repair_native", track_b="pre_repair_native",
            sel_a="native_top1", sel_b="p1b_prediface_top1",
            B=int(args.bootstrap_B), seed=int(args.bootstrap_seed),
        )
        if any(v.get("post_repair_pure") is not None for v in arm_a["per_target"].values()):
            comp_rep_vs_nat_b = compare_two_arms(
                arm_a, arm_a,
                track_a="pre_repair_native", track_b="post_repair_pure",
                sel_a="native_top1", sel_b="native_top1",
                B=int(args.bootstrap_B), seed=int(args.bootstrap_seed),
            )

    payload = {
        "scorer_version": "score_and_compare_v3_vs_native_v1",
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "bootstrap_B": int(args.bootstrap_B),
        "bootstrap_seed": int(args.bootstrap_seed),
        "p1b_prediface_locked_weights": P1B_PREDIFACE_WEIGHTS,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "aggregate_arm_a": agg_a,
        "aggregate_arm_b": agg_b,
        "paired_b_vs_a_native_top1": comp_b_vs_a,
        "paired_p1b_prediface_vs_native": comp_p1b_vs_nat_b,
        "paired_post_repair_vs_pre_repair": comp_rep_vs_nat_b,
    }
    j_sha = atomic_write_json(out_dir / "unified_eval_comparison.json", payload)
    md = render_eval_markdown(arm_a, arm_b, agg_a, agg_b, comp_b_vs_a, comp_rep_vs_nat_b, args.title)
    m_sha = atomic_write_text(out_dir / "unified_eval_comparison.md", md)
    print(
        f"[UNIFIED-SCORER PASS] arm_a={arm_a['arm_name']}({arm_a['n_targets']}) "
        f"arm_b={arm_b['arm_name'] if arm_b else 'NONE'}({arm_b['n_targets'] if arm_b else 0}) "
        f"| json={j_sha[:16]} md={m_sha[:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
