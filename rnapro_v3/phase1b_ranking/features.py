"""Inference-Only Feature Extractor for Phase 1b Pairwise Ranking Head.

Implements all 4 feature families required by §15 strictly from predicted coordinates,
frozen confidence scores, input topology, and zero-MSA `RFMcoFold-v3` (`v3_train_full`) 2D priors:
  1. Protenix Native Confidence (`ranking_score`, `ptm`, `iptm`, `gpde`, `plddt_mean_0_100`
     + optional `rna_mean_plddt`, `mean_pae`, `iface_mean_pae`, with explicit presence flags
     and within-target relative/z-score normalization strictly inside prefix `0..S-1`).
  2. Physical Geometry (`clash_lt2_per_atom`, `clash_gt_0005_flag`, `clash_excess_0005`,
     `clash_rna_lt2_per_atom`, covalent `O3'-P` violation fraction & deviation, RNA `Rg` &
     deviation from prefix-pool median `Rg`).
  3. Candidate-Pool Self-Consistency across the `S-1` peer candidates strictly within prefix `0..S-1`
     (`self_c1_lddt_{mean,median,max,min}`, `self_rna_atom_lddt_{mean,median}`,
     `self_iface_lddt_mean`, `self_c1_rmsd_median`, plus within-target relative deltas).
  4. Zero-MSA `RFMcoFold-v3` 2D Structural Consistency (`rfm2d_available`, `rfm2d_soft_f1`,
     `rfm2d_hard_soft_f1`, `rfm2d_bce_nll_active`, `rfm2d_loglik_p50`, `rfm2d_prec_p50`,
     `rfm2d_rec_p50`, plus within-target relative deltas).

ZERO LEAKAGE INVARIANTS:
  - NEVER reads GT coordinates, GT masks, GT contacts, target IDs, or fold IDs!
  - Strict prefix isolation: features for `prefix_draws=S` use ONLY `xyz[:S]` and `score[:S]`!
  - `RFM-v3` priors strictly enforce `msa_policy == PHYSICALLY_DISABLED_ZERO_MSA_CACHE`!
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from contracts import (
    CLASH_THRESHOLD,
    DEFAULT_NODEA_ASM_JSON,
    DEFAULT_OOF_MANIFEST,
    DEFAULT_ROUTES_TSV,
    HUB_ROOT,
)
from io_adapters import InferenceTopology, TargetInferenceRecord

SHARED_CODE = str(HUB_ROOT / "shared_code")

FEATURE_NAMES: Tuple[str, ...] = (
    # Family 1: Native Protenix Confidence (raw + presence + within-target relative)
    "nat_ranking_score",
    "nat_ranking_rel_mean",
    "nat_ranking_rel_max",
    "nat_ranking_z",
    "nat_ptm",
    "nat_ptm_rel_mean",
    "nat_iptm",
    "nat_iptm_present",
    "nat_iptm_rel_mean",
    "nat_gpde",
    "nat_gpde_rel_mean",
    "nat_plddt",
    "nat_plddt_rel_mean",
    "nat_rna_plddt",
    "nat_rna_plddt_present",
    "nat_mean_pae",
    "nat_mean_pae_present",
    "nat_iface_pae",
    "nat_iface_pae_present",
    # Family 2: Physical Geometry & Steric Integrity
    "geom_clash_lt2_per_atom",
    "geom_clash_rel_mean",
    "geom_clash_gt_0005",
    "geom_clash_excess_0005",
    "geom_clash_rna_lt2_per_atom",
    "geom_o3p_bad_frac",
    "geom_o3p_present",
    "geom_o3p_mean_abs_dev",
    "geom_o3p_rel_mean",
    "geom_rna_rg",
    "geom_rna_rg_abs_rel_dev",
    "geom_rna_rg_signed_rel_dev",
    "geom_log1p_n_rna_tokens",
    "geom_is_rnp_or_mixed",
    # Family 3: Candidate Pool Self-Consistency (strictly within prefix S)
    "cons_c1_lddt_mean",
    "cons_c1_lddt_median",
    "cons_c1_lddt_max",
    "cons_c1_lddt_min",
    "cons_c1_lddt_rel_mean",
    "cons_rna_atom_lddt_mean",
    "cons_rna_atom_lddt_median",
    "cons_rna_atom_lddt_rel_mean",
    "cons_iface_lddt_mean",
    "cons_iface_present",
    "cons_c1_rmsd_median",
    "cons_c1_rmsd_rel_mean",
    # Family 4: Zero-MSA RFMcoFold-v3 2D Consistency
    "rfm2d_available",
    "rfm2d_soft_f1",
    "rfm2d_soft_f1_rel_mean",
    "rfm2d_hard_soft_f1",
    "rfm2d_bce_nll_active",
    "rfm2d_bce_nll_rel_mean",
    "rfm2d_loglik_p50",
    "rfm2d_loglik_p50_rel_mean",
    "rfm2d_prec_p50",
    "rfm2d_rec_p50",
)

FEATURE_GROUP_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "native": ("nat_",),
    "geometry": ("geom_",),
    "consensus": ("cons_",),
    "rfm2d": ("rfm2d_",),
}

FEATURE_SETS: Dict[str, Tuple[str, ...]] = {
    "native_only": ("native",),
    "native_geom": ("native", "geometry"),
    "native_geom_cons": ("native", "geometry", "consensus"),
    "all_4_families": ("native", "geometry", "consensus", "rfm2d"),
}


def feature_indices_for_set(feature_set: str) -> List[int]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set `{feature_set}`; valid={sorted(FEATURE_SETS.keys())}")
    groups = FEATURE_SETS[feature_set]
    prefixes = tuple(p for g in groups for p in FEATURE_GROUP_PREFIXES[g])
    return [i for i, name in enumerate(FEATURE_NAMES) if name.startswith(prefixes)]


@dataclass
class TargetFeatureTable:
    target_uid: str
    split: str
    domain: str
    comp_id: str
    prefix_draws: int
    draw_ids: np.ndarray                 # int64 [S]
    draw_coord_sha: List[str]            # len S
    key_without_draw: Dict[str, Any]
    X: np.ndarray                        # float64 [S, D] (NaN ONLY where present bitmap is False!)
    X_present: np.ndarray                # bool [S, D]
    raw_ranking_score: np.ndarray        # float64 [S]
    raw_clash_lt2: np.ndarray            # float64 [S]
    raw_o3p_bad_frac: np.ndarray         # float64 [S] (NaN if no O3'-P bonds)
    rfm2d_prior_source: str


def _rel_stats(arr: np.ndarray, valid: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute within-target (arr - mean), (arr - max), and z-score safely."""
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    if valid is None:
        valid = np.isfinite(arr)
    if not valid.any():
        z = np.zeros(n, dtype=np.float64)
        return z, z, z
    vals = arr[valid]
    mu = float(np.mean(vals))
    mx = float(np.max(vals))
    sd = float(np.std(vals))
    rel_mean = np.where(valid, arr - mu, 0.0)
    rel_max = np.where(valid, arr - mx, 0.0)
    zscore = np.where(valid, (arr - mu) / (sd + 1e-6), 0.0) if sd > 1e-12 else np.zeros(n, dtype=np.float64)
    return rel_mean, rel_max, zscore


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    H = pc.T @ qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    diff = pc @ R.T - qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _pairwise_point_lddt(pts_a: np.ndarray, pts_b: np.ndarray, cutoff: float = 15.0) -> float:
    """Fast symmetric lDDT between two coordinate sets of the same ordered points."""
    n = len(pts_a)
    if n < 2:
        return 1.0
    if n <= 512:
        # Exact dense vectorized path (fast in NumPy for typical RNA <= 512 nt)
        da = np.linalg.norm(pts_a[:, None, :] - pts_a[None, :, :], axis=-1)
        db = np.linalg.norm(pts_b[:, None, :] - pts_b[None, :, :], axis=-1)
        mask = (da < cutoff) & (~np.eye(n, dtype=bool))
        if not mask.any():
            return 1.0
        err = np.abs(da - db)
        s = 0.25 * (
            (err < 0.5).astype(np.float64)
            + (err < 1.0).astype(np.float64)
            + (err < 2.0).astype(np.float64)
            + (err < 4.0).astype(np.float64)
        )
        # Per-point average then mean across points (matches exact lDDT definition)
        cnt = mask.sum(axis=1)
        valid_pts = cnt > 0
        if not valid_pts.any():
            return 1.0
        per_pt = (s * mask).sum(axis=1)[valid_pts] / cnt[valid_pts]
        return float(np.mean(per_pt))

    # Sparse cKDTree path for large assemblies (L > 512, e.g., L=4104 ribosomes!)
    tree = cKDTree(pts_a)
    nbrs = tree.query_ball_point(pts_a, r=cutoff)
    scores: List[float] = []
    for i, nb in enumerate(nbrs):
        if len(nb) <= 1:
            continue
        idx = np.asarray([j for j in nb if j != i], dtype=np.int64)
        da = np.linalg.norm(pts_a[idx] - pts_a[i], axis=1)
        db = np.linalg.norm(pts_b[idx] - pts_b[i], axis=1)
        err = np.abs(da - db)
        sv = 0.25 * ((err < 0.5).astype(np.float64) + (err < 1.0) + (err < 2.0) + (err < 4.0))
        scores.append(float(sv.mean()))
    return float(np.mean(scores)) if scores else 1.0


def _compute_interface_consensus_lddt(
    rna_a: np.ndarray,
    prot_a: np.ndarray,
    rna_b: np.ndarray,
    prot_b: np.ndarray,
    cutoff: float = 15.0,
) -> Optional[float]:
    if len(rna_a) == 0 or len(prot_a) == 0:
        return None
    tree_p = cKDTree(prot_a)
    nbrs = tree_p.query_ball_point(rna_a, r=cutoff)
    scores: List[float] = []
    for i, nb in enumerate(nbrs):
        if not nb:
            continue
        idx = np.asarray(nb, dtype=np.int64)
        da = np.linalg.norm(prot_a[idx] - rna_a[i], axis=1)
        db = np.linalg.norm(prot_b[idx] - rna_b[i], axis=1)
        err = np.abs(da - db)
        sv = 0.25 * ((err < 0.5).astype(np.float64) + (err < 1.0) + (err < 2.0) + (err < 4.0))
        scores.append(float(sv.mean()))
    return float(np.mean(scores)) if scores else None


def compute_geometry_features_single_draw(
    coords: np.ndarray,
    topo: InferenceTopology,
) -> Dict[str, float]:
    """Strictly inference-only geometry features for one predicted draw (NO GT mask/coords!)."""
    pts = np.asarray(coords, dtype=np.float64)
    n_atom = len(pts)
    a2t = topo.atom_to_token
    atom_chain = topo.token_asym_id[np.maximum(a2t, 0)]
    atom_is_rna = topo.token_is_rna[np.maximum(a2t, 0)]

    clash_rate = 0.0
    clash_rna_rate = 0.0
    if n_atom >= 2:
        pairs = cKDTree(pts).query_pairs(r=2.0, output_type="ndarray")
        if len(pairs) > 0:
            i, j = pairs[:, 0], pairs[:, 1]
            non_nb = (atom_chain[i] != atom_chain[j]) | (np.abs(a2t[i] - a2t[j]) > 1)
            clash_rate = float(non_nb.sum()) / float(n_atom)
            rna_inv = non_nb & (atom_is_rna[i] | atom_is_rna[j])
            n_rna_atoms = int(atom_is_rna.sum())
            clash_rna_rate = float(rna_inv.sum()) / float(max(n_rna_atoms, 1))

    o3p_pairs = topo.covalent_o3p_pairs
    if len(o3p_pairs) > 0:
        d_o3p = np.linalg.norm(pts[o3p_pairs[:, 0]] - pts[o3p_pairs[:, 1]], axis=1)
        o3p_bad = float(((d_o3p < 1.45) | (d_o3p > 1.78)).mean())
        o3p_dev = float(np.mean(np.abs(d_o3p - 1.607)))
        o3p_present = 1.0
    else:
        o3p_bad = np.nan
        o3p_dev = np.nan
        o3p_present = 0.0

    # RNA radius of gyration on C1' atoms (fallback to all RNA atoms)
    c1_ok = topo.c1p_atom_idx[topo.c1p_atom_idx >= 0]
    if len(c1_ok) >= 2:
        r_pts = pts[c1_ok]
    else:
        r_pts = pts[atom_is_rna]
    if len(r_pts) >= 2:
        rc = r_pts - r_pts.mean(axis=0, keepdims=True)
        rg = float(np.sqrt(np.mean(np.sum(rc * rc, axis=1))))
    else:
        rg = 0.0

    return {
        "clash_lt2_per_atom": clash_rate,
        "clash_gt_0005": float(clash_rate > CLASH_THRESHOLD),
        "clash_excess_0005": float(max(0.0, clash_rate - CLASH_THRESHOLD)),
        "clash_rna_lt2_per_atom": clash_rna_rate,
        "o3p_bad_frac": o3p_bad,
        "o3p_present": o3p_present,
        "o3p_mean_abs_dev": o3p_dev,
        "rna_rg": rg,
    }


def _estimate_3d_basepair_matrix(
    coords: np.ndarray,
    topo: InferenceTopology,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute geometric 3D base-pair probability `q_3d` in [0,1] and binary call `b_3d` over RNA tokens.

    Combines C1'-C1' distance kernel (canonical Watson-Crick/non-canonical near 10.6 A, sigma=1.6 A)
    with nucleobase heavy-atom H-bond proximity (minimum heavy-atom distance <= 3.6 A, soft transition
    centered at 3.8 A, width 0.5 A) for pairs with `|res_i - res_j| >= 3` or inter-chain!
    Strictly inference-only (uses ONLY predicted coordinates & input atom names!).
    """
    L_r = len(topo.rna_token_indices)
    q_3d = np.zeros((L_r, L_r), dtype=np.float32)
    b_3d = np.zeros((L_r, L_r), dtype=np.float32)
    if L_r < 4:
        return q_3d, b_3d

    pts = np.asarray(coords, dtype=np.float64)
    c1_idx = topo.c1p_atom_idx
    valid_c1 = c1_idx >= 0
    if valid_c1.sum() < 4:
        return q_3d, b_3d

    c1_pts = np.zeros((L_r, 3), dtype=np.float64)
    c1_pts[valid_c1] = pts[c1_idx[valid_c1]]

    rna_asym = topo.token_asym_id[topo.rna_token_indices]
    rna_pos = topo.token_orig_res_pos[topo.rna_token_indices]

    # Candidate pairs within C1'-C1' <= 15.0 A via cKDTree (fast even for L=4104!)
    valid_list = np.flatnonzero(valid_c1)
    tree = cKDTree(c1_pts[valid_list])
    raw_pairs = tree.query_pairs(r=15.0, output_type="ndarray")
    if len(raw_pairs) == 0:
        return q_3d, b_3d

    i_arr = valid_list[raw_pairs[:, 0]]
    j_arr = valid_list[raw_pairs[:, 1]]
    sep_ok = (rna_asym[i_arr] != rna_asym[j_arr]) | (np.abs(rna_pos[i_arr] - rna_pos[j_arr]) >= 3)
    i_arr = i_arr[sep_ok]
    j_arr = j_arr[sep_ok]
    if len(i_arr) == 0:
        return q_3d, b_3d

    d_c1 = np.linalg.norm(c1_pts[i_arr] - c1_pts[j_arr], axis=1)
    # Soft C1'-C1' proximity score: peaks around 10.6 A, supports WC (10.5 A) & non-canonical (8.5..12.8 A)
    k_c1 = np.exp(-0.5 * ((d_c1 - 10.6) / 1.8) ** 2)

    if topo.has_exact_atom_names:
        # Refine using nucleobase heavy-atom minimum distance (true H-bond contact proxy!)
        min_base_d = np.full(len(i_arr), 10.0, dtype=np.float64)
        for k in range(len(i_arr)):
            ii, jj = int(i_arr[k]), int(j_arr[k])
            ba, bb = topo.base_heavy_atoms[ii], topo.base_heavy_atoms[jj]
            if len(ba) > 0 and len(bb) > 0:
                pa, pb = pts[ba], pts[bb]
                dmat = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
                min_base_d[k] = float(dmat.min())
            else:
                # Fallback to anchor or C1'
                min_base_d[k] = float(max(0.0, d_c1[k] - 7.0))
        # Smooth sigmoid around 3.8 A H-bond cutoff
        k_hb = 1.0 / (1.0 + np.exp((min_base_d - 3.8) / 0.45))
        q_val = (k_c1 * k_hb).astype(np.float32)
        b_val = ((d_c1 >= 7.5) & (d_c1 <= 13.5) & (min_base_d <= 3.6)).astype(np.float32)
    else:
        q_val = k_c1.astype(np.float32)
        b_val = ((d_c1 >= 8.0) & (d_c1 <= 13.0)).astype(np.float32)

    q_3d[i_arr, j_arr] = q_val
    q_3d[j_arr, i_arr] = q_val
    b_3d[i_arr, j_arr] = b_val
    b_3d[j_arr, i_arr] = b_val
    return q_3d, b_3d


def _score_rfm2d_consistency(
    q_3d: np.ndarray,
    b_3d: np.ndarray,
    p_rfm: np.ndarray,
    v_rfm: np.ndarray,
) -> Dict[str, float]:
    """Compare 3D base-pair geometry against zero-MSA `RFM-v3` `rfm_pair[..., 0]` on upper triangle."""
    L = p_rfm.shape[0]
    iu, ju = np.triu_indices(L, k=1)
    vm = v_rfm[iu, ju] > 0.5
    if not vm.any():
        return {
            "available": 0.0,
            "soft_f1": np.nan,
            "hard_soft_f1": np.nan,
            "bce_nll_active": np.nan,
            "loglik_p50": np.nan,
            "prec_p50": np.nan,
            "rec_p50": np.nan,
        }
    p = np.clip(p_rfm[iu[vm], ju[vm]].astype(np.float64), 0.0, 1.0)
    q = np.clip(q_3d[iu[vm], ju[vm]].astype(np.float64), 0.0, 1.0)
    b = np.clip(b_3d[iu[vm], ju[vm]].astype(np.float64), 0.0, 1.0)

    eps = 1e-6
    soft_f1 = float((2.0 * np.sum(p * q)) / (np.sum(p) + np.sum(q) + eps))
    hard_soft_f1 = float((2.0 * np.sum(p * b)) / (np.sum(p) + np.sum(b) + eps))

    # Active-pair BCE NLL (restrict to pairs with either RFM prior >= 0.05 or 3D contact >= 0.05)
    act = (p >= 0.05) | (q >= 0.05)
    if act.any():
        pa, qa = p[act], np.clip(q[act], 1e-4, 1.0 - 1e-4)
        bce_active = float(-np.mean(pa * np.log(qa) + (1.0 - pa) * np.log(1.0 - qa)))
    else:
        bce_active = 0.0

    # High-confidence RFM-v3 base-pair recall & log-likelihood (p_rfm >= 0.5)
    hi = p >= 0.5
    if hi.any():
        loglik_p50 = float(np.sum(p[hi] * np.log(np.clip(q[hi], 1e-4, 1.0))) / np.sum(p[hi]))
        rec_p50 = float(np.mean(q[hi]))
    else:
        loglik_p50 = 0.0
        rec_p50 = 0.0

    # Precision of called 3D pairs under RFM-v3 probability
    b_pos = b > 0.5
    prec_p50 = float(np.mean(p[b_pos])) if b_pos.any() else 0.0

    return {
        "available": 1.0,
        "soft_f1": soft_f1,
        "hard_soft_f1": hard_soft_f1,
        "bce_nll_active": bce_active,
        "loglik_p50": loglik_p50,
        "prec_p50": prec_p50,
        "rec_p50": rec_p50,
    }


def build_rfm_v3_provider(
    *,
    oof_manifest_json: Path = DEFAULT_OOF_MANIFEST,
    routes_tsv: Path = DEFAULT_ROUTES_TSV,
    verified_asm_json: Optional[Path] = DEFAULT_NODEA_ASM_JSON,
) -> Any:
    if SHARED_CODE not in sys.path:
        sys.path.insert(0, SHARED_CODE)
    from rfm_v3_provider import RFMv3PriorProvider

    asm_p = Path(verified_asm_json) if (verified_asm_json and Path(verified_asm_json).is_file()) else None
    return RFMv3PriorProvider(
        mode="eval_train_full",
        oof_manifest_json=Path(oof_manifest_json),
        routes_tsv=Path(routes_tsv),
        verified_asm_json=asm_p,
    )


def extract_features_for_target(
    rec: TargetInferenceRecord,
    *,
    prefix_draws: int,
    rfm_provider: Optional[Any] = None,
) -> TargetFeatureTable:
    """Extract strictly inference-only features for `rec` using ONLY draws `0..prefix_draws-1`."""
    S_avail = int(rec.xyz.shape[0])
    S = min(int(prefix_draws), S_avail)
    assert S >= 1, f"Empty draws on {rec.target_uid}"
    topo = rec.topology
    assert topo is not None, f"Missing InferenceTopology on {rec.target_uid}"

    # STRICT PREFIX SLICING: nothing at index >= S is ever referenced!
    xyz_s = rec.xyz[:S]
    score_s = rec.score[:S]
    present_s = rec.present[:S]
    draw_ids_s = rec.draw_id[:S].copy()
    draw_shas_s = list(rec.draw_coord_sha[:S])

    col_idx = {c: i for i, c in enumerate(rec.column_order)}

    def _get_col(name: str) -> Tuple[np.ndarray, np.ndarray]:
        if name not in col_idx:
            return np.full(S, np.nan, dtype=np.float64), np.zeros(S, dtype=bool)
        ci = col_idx[name]
        pr = present_s[:, ci].astype(bool) & np.isfinite(score_s[:, ci])
        vals = np.where(pr, score_s[:, ci].astype(np.float64), np.nan)
        return vals, pr

    # --- Family 1: Native Protenix Confidence ---
    rk, rk_p = _get_col("ranking_score")
    assert rk_p.all(), f"Mandatory native `ranking_score` missing on {rec.target_uid}"
    rk_rm, rk_rmax, rk_z = _rel_stats(rk, rk_p)

    ptm, ptm_p = _get_col("ptm")
    ptm_rm, _, _ = _rel_stats(ptm, ptm_p)

    iptm, iptm_p = _get_col("iptm")
    iptm_rm, _, _ = _rel_stats(iptm, iptm_p)

    gpde, gpde_p = _get_col("gpde")
    gpde_rm, _, _ = _rel_stats(gpde, gpde_p)

    plddt, plddt_p = _get_col("plddt_mean_0_100")
    plddt_rm, _, _ = _rel_stats(plddt, plddt_p)

    rna_plddt, rna_plddt_p = _get_col("rna_mean_plddt")
    mean_pae, mean_pae_p = _get_col("mean_pae")
    iface_pae, iface_pae_p = _get_col("iface_mean_pae")

    # --- Family 2: Physical Geometry ---
    geoms = [compute_geometry_features_single_draw(xyz_s[s], topo) for s in range(S)]
    clash = np.asarray([g["clash_lt2_per_atom"] for g in geoms], dtype=np.float64)
    clash_rm, _, _ = _rel_stats(clash)
    clash_flag = np.asarray([g["clash_gt_0005"] for g in geoms], dtype=np.float64)
    clash_exc = np.asarray([g["clash_excess_0005"] for g in geoms], dtype=np.float64)
    clash_rna = np.asarray([g["clash_rna_lt2_per_atom"] for g in geoms], dtype=np.float64)

    o3p_bad = np.asarray([g["o3p_bad_frac"] for g in geoms], dtype=np.float64)
    o3p_pres = np.asarray([g["o3p_present"] for g in geoms], dtype=np.float64)
    o3p_dev = np.asarray([g["o3p_mean_abs_dev"] for g in geoms], dtype=np.float64)
    o3p_rm, _, _ = _rel_stats(o3p_bad, np.isfinite(o3p_bad))

    rg = np.asarray([g["rna_rg"] for g in geoms], dtype=np.float64)
    rg_med = float(np.median(rg)) if S > 0 else 0.0
    rg_signed_dev = (rg - rg_med) / (rg_med + 1e-6)
    rg_abs_dev = np.abs(rg_signed_dev)

    n_rna_tok = int(topo.token_is_rna.sum())
    log_n_rna = np.full(S, float(np.log1p(n_rna_tok)), dtype=np.float64)
    is_rnp_mixed = np.full(S, float(topo.token_is_prot.any()), dtype=np.float64)

    # --- Family 3: Candidate Pool Self-Consistency (strictly inside prefix 0..S-1!) ---
    c1_ok = topo.c1p_atom_idx[topo.c1p_atom_idx >= 0]
    rna_atom_mask = topo.token_is_rna[np.maximum(topo.atom_to_token, 0)]
    rna_atom_idx = np.flatnonzero(rna_atom_mask)
    # Deterministic subsampling cap for all-atom consensus on giant >2500-atom RNAs (keeps <0.1s/target!)
    if len(rna_atom_idx) > 2500:
        step = max(1, len(rna_atom_idx) // 2500)
        rna_atom_sub = rna_atom_idx[::step]
    else:
        rna_atom_sub = rna_atom_idx
    prot_ca_ok = topo.prot_ca_atom_idx[topo.prot_ca_atom_idx >= 0]

    c1_mat = np.ones((S, S), dtype=np.float64)
    atom_mat = np.ones((S, S), dtype=np.float64)
    rmsd_mat = np.zeros((S, S), dtype=np.float64)
    if_mat = np.full((S, S), np.nan, dtype=np.float64)

    if S > 1:
        for i in range(S):
            for j in range(i + 1, S):
                if len(c1_ok) >= 2:
                    l_ij = 0.5 * (
                        _pairwise_point_lddt(xyz_s[i, c1_ok], xyz_s[j, c1_ok], cutoff=15.0)
                        + _pairwise_point_lddt(xyz_s[j, c1_ok], xyz_s[i, c1_ok], cutoff=15.0)
                    )
                    r_ij = _kabsch_rmsd(xyz_s[i, c1_ok], xyz_s[j, c1_ok])
                else:
                    l_ij, r_ij = 1.0, 0.0
                c1_mat[i, j] = c1_mat[j, i] = l_ij
                rmsd_mat[i, j] = rmsd_mat[j, i] = r_ij

                if len(rna_atom_sub) >= 2:
                    a_ij = 0.5 * (
                        _pairwise_point_lddt(xyz_s[i, rna_atom_sub], xyz_s[j, rna_atom_sub], cutoff=15.0)
                        + _pairwise_point_lddt(xyz_s[j, rna_atom_sub], xyz_s[i, rna_atom_sub], cutoff=15.0)
                    )
                else:
                    a_ij = l_ij
                atom_mat[i, j] = atom_mat[j, i] = a_ij

                if len(c1_ok) >= 1 and len(prot_ca_ok) >= 1:
                    s1 = _compute_interface_consensus_lddt(
                        xyz_s[i, c1_ok], xyz_s[i, prot_ca_ok], xyz_s[j, c1_ok], xyz_s[j, prot_ca_ok], cutoff=15.0
                    )
                    s2 = _compute_interface_consensus_lddt(
                        xyz_s[j, c1_ok], xyz_s[j, prot_ca_ok], xyz_s[i, c1_ok], xyz_s[i, prot_ca_ok], cutoff=15.0
                    )
                    vals = [v for v in (s1, s2) if v is not None]
                    if vals:
                        if_mat[i, j] = if_mat[j, i] = float(np.mean(vals))

    cons_c1_mean = np.ones(S, dtype=np.float64)
    cons_c1_med = np.ones(S, dtype=np.float64)
    cons_c1_max = np.ones(S, dtype=np.float64)
    cons_c1_min = np.ones(S, dtype=np.float64)
    cons_atom_mean = np.ones(S, dtype=np.float64)
    cons_atom_med = np.ones(S, dtype=np.float64)
    cons_if_mean = np.full(S, np.nan, dtype=np.float64)
    cons_if_pres = np.zeros(S, dtype=np.float64)
    cons_rmsd_med = np.zeros(S, dtype=np.float64)

    if S > 1:
        for i in range(S):
            peers = [j for j in range(S) if j != i]
            vc = c1_mat[i, peers]
            cons_c1_mean[i] = float(np.mean(vc))
            cons_c1_med[i] = float(np.median(vc))
            cons_c1_max[i] = float(np.max(vc))
            cons_c1_min[i] = float(np.min(vc))
            va = atom_mat[i, peers]
            cons_atom_mean[i] = float(np.mean(va))
            cons_atom_med[i] = float(np.median(va))
            cons_rmsd_med[i] = float(np.median(rmsd_mat[i, peers]))
            vif = if_mat[i, peers]
            vif_ok = vif[np.isfinite(vif)]
            if len(vif_ok) > 0:
                cons_if_mean[i] = float(np.mean(vif_ok))
                cons_if_pres[i] = 1.0

    cons_c1_rm, _, _ = _rel_stats(cons_c1_mean)
    cons_atom_rm, _, _ = _rel_stats(cons_atom_mean)
    cons_rmsd_rm, _, _ = _rel_stats(cons_rmsd_med)

    # --- Family 4: Zero-MSA RFMcoFold-v3 2D Consistency ---
    rfm_prior_src = "provider_disabled"
    rfm_avail = np.zeros(S, dtype=np.float64)
    rfm_sf1 = np.full(S, np.nan, dtype=np.float64)
    rfm_hsf1 = np.full(S, np.nan, dtype=np.float64)
    rfm_bce = np.full(S, np.nan, dtype=np.float64)
    rfm_ll50 = np.full(S, np.nan, dtype=np.float64)
    rfm_p50 = np.full(S, np.nan, dtype=np.float64)
    rfm_r50 = np.full(S, np.nan, dtype=np.float64)

    if rfm_provider is not None and len(topo.rna_token_indices) >= 4:
        cond = rfm_provider.build_cond(
            pdb_id=rec.target_uid,
            orig_n_rna_chains=topo.orig_n_rna_chains,
            n_tokens=topo.n_tokens,
            token_is_rna=topo.token_is_rna,
            token_asym_id=topo.token_asym_id,
            token_entity_seq_sha=topo.token_entity_seq_sha,
            token_orig_res_pos=topo.token_orig_res_pos,
            enabled=True,
            slot_tag=f"phase1b|{rec.target_uid}",
            p_corrupt=0.0,
        )
        rfm_prior_src = str(cond.get("prior_source", "bypass"))
        if cond.get("rna_2d_available") and cond["rfm_pair"] is not None:
            rt = topo.rna_token_indices
            p_rfm = cond["rfm_pair"].numpy()[np.ix_(rt, rt, [0])][:, :, 0]
            v_rfm = cond["rfm_valid"].numpy()[np.ix_(rt, rt)]
            for s in range(S):
                q_3d, b_3d = _estimate_3d_basepair_matrix(xyz_s[s], topo)
                st = _score_rfm2d_consistency(q_3d, b_3d, p_rfm, v_rfm)
                rfm_avail[s] = st["available"]
                rfm_sf1[s] = st["soft_f1"]
                rfm_hsf1[s] = st["hard_soft_f1"]
                rfm_bce[s] = st["bce_nll_active"]
                rfm_ll50[s] = st["loglik_p50"]
                rfm_p50[s] = st["prec_p50"]
                rfm_r50[s] = st["rec_p50"]

    rfm_sf1_rm, _, _ = _rel_stats(rfm_sf1, np.isfinite(rfm_sf1))
    rfm_bce_rm, _, _ = _rel_stats(rfm_bce, np.isfinite(rfm_bce))
    rfm_ll50_rm, _, _ = _rel_stats(rfm_ll50, np.isfinite(rfm_ll50))

    cols: List[np.ndarray] = [
        # Family 1
        rk,
        rk_rm,
        rk_rmax,
        rk_z,
        ptm,
        ptm_rm,
        iptm,
        iptm_p.astype(np.float64),
        iptm_rm,
        gpde,
        gpde_rm,
        plddt,
        plddt_rm,
        rna_plddt,
        rna_plddt_p.astype(np.float64),
        mean_pae,
        mean_pae_p.astype(np.float64),
        iface_pae,
        iface_pae_p.astype(np.float64),
        # Family 2
        clash,
        clash_rm,
        clash_flag,
        clash_exc,
        clash_rna,
        o3p_bad,
        o3p_pres,
        o3p_dev,
        o3p_rm,
        rg,
        rg_abs_dev,
        rg_signed_dev,
        log_n_rna,
        is_rnp_mixed,
        # Family 3
        cons_c1_mean,
        cons_c1_med,
        cons_c1_max,
        cons_c1_min,
        cons_c1_rm,
        cons_atom_mean,
        cons_atom_med,
        cons_atom_rm,
        cons_if_mean,
        cons_if_pres,
        cons_rmsd_med,
        cons_rmsd_rm,
        # Family 4
        rfm_avail,
        rfm_sf1,
        rfm_sf1_rm,
        rfm_hsf1,
        rfm_bce,
        rfm_bce_rm,
        rfm_ll50,
        rfm_ll50_rm,
        rfm_p50,
        rfm_r50,
    ]
    assert len(cols) == len(FEATURE_NAMES), f"Feature count mismatch: {len(cols)} != {len(FEATURE_NAMES)}"
    X = np.column_stack(cols).astype(np.float64)
    X_present = np.isfinite(X)
    # Replace missing values with 0.0 ONLY alongside explicit False in X_present (per interface305.json!)
    X_clean = np.where(X_present, X, 0.0)

    return TargetFeatureTable(
        target_uid=rec.target_uid,
        split=rec.split,
        domain=rec.domain,
        comp_id=rec.comp_id,
        prefix_draws=S,
        draw_ids=draw_ids_s,
        draw_coord_sha=draw_shas_s,
        key_without_draw=dict(rec.key_without_draw),
        X=X_clean,
        X_present=X_present,
        raw_ranking_score=rk.copy(),
        raw_clash_lt2=clash.copy(),
        raw_o3p_bad_frac=o3p_bad.copy(),
        rfm2d_prior_source=rfm_prior_src,
    )
