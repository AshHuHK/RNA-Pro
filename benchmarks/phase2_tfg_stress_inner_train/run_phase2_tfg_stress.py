#!/usr/bin/env python3
"""Task B (§19): Phase 2 TFG Stress Benchmark on Strictly `inner_train.jsonl` Targets (RTX 4090 FP32).

Three comprehensive experiments (ZERO overlap with `f0/f1/f2/D/E`, STRICT OOF `v3_fold0`/`v3_fold1` RFM-v3 priors,
ZERO modifications to `Protenix_v3` or `phase2_tfg_proto/`):
  - Part 1 (16 diverse `inner_train` targets, S=5):
      `Arm0_RAW` vs `Arm1_TFG_Clash_O3P` vs `Arm2_TFG_Clash_O3P_OOF_RFMv3`
  - Part 2 (6 hard RNA targets from the 16, S=5):
      4 noisy simulated experimental constraint modalities (each paired with `E_clash + E_o3p` geometry protection):
        1. `Mod1_NMR_NOE`: 10% sparse long-range (`|i-j|>=6`, `d<=12 A`) C1'/N1-N9 pairs + realistic noisy bounds
        2. `Mod2_SAXS_Rg`: GT C1' Rg perturbed by `Uniform(-5%, +5%)` realistic SAXS error
        3. `Mod3_CryoEM_8A`: Synthetic 8 A resolution density map (4 A grid, sigma=3.40 A, 5% noise),
           SE(3)-aligned via map-only principal axes (4 proper sign flips, ZERO GT pose leakage!)
        4. `Mod4_SHAPE_DMS`: Noisy 1D probing reactivity (`paired ~ N(0.15,0.15)`, `unpaired ~ N(0.75,0.20)`)
  - Part 3 (4 multi-chain / flexible RNA targets from the 16, S=5):
      `Arm0_RAW` vs `TFG(E_clash + E_o3p + E_repel_multi)` quantifying pairwise C1' RMSD diversity,
      100% clash-free / O3'-P-intact certification rate, Mean-5 and Oracle-5 lDDT.
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if sys.platform == "linux":
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402
assert str(protenix.__file__).startswith(P3)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
OUT_DIR = HUB / "node4090/phase2_tfg_stress"
F0_JSONL = LEGACY / "work_node4090_rnapro_v2/inner_val_v3/f0_dev_screen.jsonl"
F2_JSONL = LEGACY / "work_node4090_rnapro_v2/inner_val_v3/f2_rank_fit.jsonl"
MC_FULL_ASM = HUB / "node4090/rfm_v3_mc_full_inner/verified_asm_v3_nomsa.json"

for _p in (
    str(HUB / "shared_code"),
    str(HUB / "node4090/phase2_tfg_proto"),
    str(HUB / "node4090/phase1b_ranking"),
    str(HUB / "node4090/wave2_eval_suite"),
    str(LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_core"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_eval"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v2_clean/core"),
    str(LEGACY / "work_phase2_20261225/p2_core"),
    str(LEGACY / "work_phase2_20261225/p2_data"),
    str(LEGACY / "work_protenix_v2_rna_20261224"),
    str(LEGACY / "work_protenix_v2_rna_20261224/omniv21_work"),
):
    if _p not in sys.path:
        sys.path.append(_p)

import protenix.model.modules.primitives as _prims  # noqa: E402
import protenix.model.triangular.layers as _tri_layers  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from energies import (  # noqa: E402
    ClashEnergy,
    CompositeTFGGuide,
    CryoEMMapEnergy,
    MultiConformerRepulsionEnergy,
    NMRDistEnergy,
    O3PEnergy,
    RFMv3Pair2DEnergy,
    ReactivityHintEnergy,
    SAXSRgEnergy,
    TFGEnergyTerm,
    WC_PAIRS,
    WeightedTermSpec,
)
from sampler_tfg import sample_diffusion_taped_tfg  # noqa: E402
from features import _estimate_3d_basepair_matrix, _score_rfm2d_consistency  # noqa: E402
from geometry_metrics import compute_c1_lddt, compute_rna_tm_score  # noqa: E402
from io_adapters import load_inference_topology_from_bioassembly  # noqa: E402
from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_assembly_dataset import Featurizer  # noqa: E402
import prefetch_worker_v3 as pworker  # noqa: E402
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider  # noqa: E402
from rnet2_wrapper import UnifiedRNAProV3Model  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


@contextlib.contextmanager
def _fast_init():
    ot, op = _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_
    _tri_layers.trunc_normal_init_ = lambda *a, **kw: None
    _prims.trunc_normal_init_ = lambda *a, **kw: None
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_ = ot, op


def _move_to_dev(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=False)
    if isinstance(obj, dict):
        return {k: _move_to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_dev(v, dev) for v in obj]
    return obj


def _np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _seed_u32(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest()[:4], "little")


def _pca_right_handed_basis(pts: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (centroid [3], right-handed principal axes [3,3] with columns ordered by descending variance)."""
    if weights is None:
        w = np.ones(len(pts), dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    mu = (pts * w[:, None]).sum(axis=0) / w_sum
    c = pts - mu[None, :]
    cov = (c.T * w[None, :]) @ c / w_sum
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    V = evecs[:, order]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
    return mu, V


_PROPER_SIGN_FLIPS = [
    np.diag([1.0, 1.0, 1.0]),
    np.diag([1.0, -1.0, -1.0]),
    np.diag([-1.0, 1.0, -1.0]),
    np.diag([-1.0, -1.0, 1.0]),
]


class MapOnlyAlignedCryoEMEnergy(TFGEnergyTerm):
    """SE(3)-invariant wrapper around `CryoEMMapEnergy` that rigidly aligns the density map into each
    diffusion sample's current frame using ONLY the noisy map's principal axes + 4 proper sign flips
    (ZERO GT coordinates or poses ever used — 100% blind to GT frame!)."""

    name = "E_cryoem_map"

    def __init__(
        self,
        grid_coords: np.ndarray,
        target_density: np.ndarray,
        atom_indices: np.ndarray,
        *,
        sigma_angstrom: float = 3.4,
        eps: float = 1e-8,
    ) -> None:
        self._grid = np.asarray(grid_coords, dtype=np.float64).reshape(-1, 3)
        self._tgt = np.asarray(target_density, dtype=np.float64).reshape(-1)
        self._idx = np.asarray(atom_indices, dtype=np.int64).reshape(-1)
        self.sigma = float(sigma_angstrom)
        self.eps = float(eps)
        # Precompute map-only principal frame from positive density above 20% peak (zero GT info!)
        thr = float(np.max(self._tgt)) * 0.20
        pos_w = np.maximum(self._tgt - thr, 0.0)
        self._map_mu, self._map_V = _pca_right_handed_basis(self._grid, weights=pos_w)
        # Grid expressed in map principal-axis coordinates
        self._grid_pca = (self._grid - self._map_mu[None, :]) @ self._map_V  # [G, 3]

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        idx_t = torch.from_numpy(self._idx).to(device=x.device)
        tgt_t = torch.from_numpy(self._tgt).to(device=x.device, dtype=x.dtype)
        tc = tgt_t - tgt_t.mean()
        t_norm2 = torch.sum(tc * tc)
        inv_2s2 = 0.5 / (self.sigma * self.sigma)
        out_list = []
        for b in range(B):
            pts_b = x[b, idx_t, :]  # [M, 3]
            # Find best proper principal-axis rigid alignment of the map to current sample pose (no_grad!)
            with torch.no_grad():
                pts_np = pts_b.detach().cpu().numpy().astype(np.float64)
                x_mu, x_V = _pca_right_handed_basis(pts_np)
                best_cc = -2.0
                best_grid_t = None
                for S_mat in _PROPER_SIGN_FLIPS:
                    g_rot = (self._grid_pca @ S_mat) @ x_V.T + x_mu[None, :]
                    g_t = torch.from_numpy(g_rot).to(device=x.device, dtype=x.dtype)
                    d2 = torch.sum((g_t[:, None, :] - pts_b[None, :, :]) ** 2, dim=-1)
                    rho = torch.exp(-inv_2s2 * d2).sum(dim=-1)
                    rc = rho - rho.mean()
                    cc = float((torch.sum(rc * tc) / torch.sqrt(torch.sum(rc * rc) * t_norm2 + self.eps)).item())
                    if cc > best_cc:
                        best_cc = cc
                        best_grid_t = g_t
            # Differentiable 1 - CC in the selected detached map frame
            d2 = torch.sum((best_grid_t[:, None, :] - pts_b[None, :, :]) ** 2, dim=-1)
            rho = torch.exp(-inv_2s2 * d2).sum(dim=-1)
            rc = rho - rho.mean()
            cc_t = torch.sum(rc * tc) / torch.sqrt(torch.sum(rc * rc) * t_norm2 + self.eps)
            out_list.append(1.0 - cc_t)
        return torch.stack(out_list, dim=0)


def _eval_draws(
    xyz_np: np.ndarray,
    gt_c: np.ndarray,
    gt_m: np.ndarray,
    is_rna_np: np.ndarray,
    is_prot_np: np.ndarray,
    is_nuc_np: np.ndarray,
    a2t_np: np.ndarray,
    ch_np: np.ndarray,
    cov_o3p: np.ndarray,
    c1_valid: np.ndarray,
    topo: Any,
    p_rfm: np.ndarray,
    v_rfm: np.ndarray,
) -> Dict[str, Any]:
    draws = []
    S = xyz_np.shape[0]
    for s_i in range(S):
        pred = xyz_np[s_i]
        dm = _compute_lddt_domains(pred, gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np)
        gm = _clash_and_o3p(pred, gt_m, a2t_np, ch_np, cov_o3p)
        if len(cov_o3p) > 0:
            od = np.linalg.norm(pred[cov_o3p[:, 0]] - pred[cov_o3p[:, 1]], axis=1)
            o3p_bad = float(((od < 1.45) | (od > 1.78)).mean())
        else:
            o3p_bad = 0.0
        c1_pred = pred[c1_valid]
        c1_gt = gt_c[c1_valid]
        c1_rmsd = float(_kabsch_rmsd(c1_pred, c1_gt)) if len(c1_valid) >= 3 else float("nan")
        c1_tm = float(compute_rna_tm_score(c1_pred, c1_gt)) if len(c1_valid) >= 3 else float("nan")
        # C1' lDDT
        if len(c1_valid) >= 3:
            d_g = np.linalg.norm(c1_gt[:, None, :] - c1_gt[None, :, :], axis=-1)
            d_p = np.linalg.norm(c1_pred[:, None, :] - c1_pred[None, :, :], axis=-1)
            m_inc = (d_g < 30.0) & (~np.eye(len(c1_valid), dtype=bool))
            if m_inc.any():
                ad = np.abs(d_p - d_g)[m_inc]
                c1_lddt = float(0.25 * sum(float((ad < t).mean()) for t in (0.5, 1.0, 2.0, 4.0)))
            else:
                c1_lddt = float("nan")
        else:
            c1_lddt = float("nan")
        q3d, b3d = _estimate_3d_basepair_matrix(pred, topo)
        rfm_m = _score_rfm2d_consistency(q3d, b3d, p_rfm, v_rfm)
        draws.append({
            "draw_id": s_i,
            "rna_lddt": round(float(dm["rna_lddt"]), 5),
            "c1_lddt": round(c1_lddt, 5) if np.isfinite(c1_lddt) else None,
            "rna_tm": round(c1_tm, 5) if np.isfinite(c1_tm) else None,
            "c1_rmsd": round(c1_rmsd, 5) if np.isfinite(c1_rmsd) else None,
            "clash": round(float(gm["clash_lt2_per_atom"]), 6),
            "clash_gt_0005": bool(gm["clash_lt2_per_atom"] > 0.005),
            "clash_exact_zero": bool(gm["clash_lt2_per_atom"] == 0.0),
            "o3p_bad": round(o3p_bad, 6),
            "rfm2d_soft_f1": round(float(rfm_m["soft_f1"]), 5),
        })

    # Pairwise inter-sample C1' RMSD (for multi-conformer diversity!)
    pw_rmsds = []
    if len(c1_valid) >= 3 and S >= 2:
        for i in range(S):
            for j in range(i + 1, S):
                pw_rmsds.append(float(_kabsch_rmsd(xyz_np[i][c1_valid], xyz_np[j][c1_valid])))

    return {
        "mean5": {
            "rna_lddt": round(float(np.mean([d["rna_lddt"] for d in draws])), 5),
            "c1_lddt": round(float(np.mean([d["c1_lddt"] for d in draws if d["c1_lddt"] is not None])), 5),
            "rna_tm": round(float(np.mean([d["rna_tm"] for d in draws if d["rna_tm"] is not None])), 5),
            "c1_rmsd": round(float(np.mean([d["c1_rmsd"] for d in draws if d["c1_rmsd"] is not None])), 5),
            "clash": round(float(np.mean([d["clash"] for d in draws])), 6),
            "clash_gt_0005_frac": round(float(np.mean([d["clash_gt_0005"] for d in draws])), 4),
            "clash_zero_frac": round(float(np.mean([d["clash_exact_zero"] for d in draws])), 4),
            "o3p_bad": round(float(np.mean([d["o3p_bad"] for d in draws])), 6),
            "o3p_zero_frac": round(float(np.mean([d["o3p_bad"] == 0.0 for d in draws])), 4),
            "rfm2d_soft_f1": round(float(np.mean([d["rfm2d_soft_f1"] for d in draws])), 5),
            "pairwise_c1_rmsd_mean": round(float(np.mean(pw_rmsds)), 4) if pw_rmsds else None,
            "pairwise_c1_rmsd_max": round(float(np.max(pw_rmsds)), 4) if pw_rmsds else None,
        },
        "oracle5": {
            "rna_lddt": round(float(np.max([d["rna_lddt"] for d in draws])), 5),
            "c1_lddt": round(float(np.max([d["c1_lddt"] for d in draws if d["c1_lddt"] is not None])), 5),
            "rna_tm": round(float(np.max([d["rna_tm"] for d in draws if d["rna_tm"] is not None])), 5),
            "c1_rmsd": round(float(np.min([d["c1_rmsd"] for d in draws if d["c1_rmsd"] is not None])), 5),
        },
        "draws": draws,
    }


def _build_noisy_exp_constraints(
    pdb: str,
    gt_c: np.ndarray,
    gt_m: np.ndarray,
    topo: Any,
    rna_seq_str: str,
    c1_valid: np.ndarray,
) -> Dict[str, Any]:
    """Construct realistic noisy simulated experimental constraints from `inner_train` GT ONLY."""
    rng = np.random.default_rng(_seed_u32(f"EXP_SIM_250630|{pdb}"))
    n_rna = len(topo.rna_token_indices)
    c1_idx = topo.c1p_atom_idx  # [n_rna]
    # 1. Sparse NMR NOE (10% of true long-range |i-j|>=6 C1'-C1' / base-centroid pairs with d<=12 A + realistic noisy bounds)
    cand_pairs = []
    for i in range(n_rna):
        ci = int(c1_idx[i])
        if ci < 0 or not gt_m[ci]:
            continue
        for j in range(i + 6, n_rna):
            cj = int(c1_idx[j])
            if cj < 0 or not gt_m[cj]:
                continue
            d_ij = float(np.linalg.norm(gt_c[ci] - gt_c[cj]))
            if d_ij <= 12.0:
                cand_pairs.append((ci, cj, d_ij))
    n_keep = max(min(len(cand_pairs), 8), int(round(0.10 * len(cand_pairs)))) if cand_pairs else 0
    if n_keep > 0:
        pick_idx = rng.choice(len(cand_pairs), size=n_keep, replace=False)
        nmr_pairs = np.asarray([[cand_pairs[k][0], cand_pairs[k][1]] for k in pick_idx], dtype=np.int64)
        d_true = np.asarray([cand_pairs[k][2] for k in pick_idx], dtype=np.float64)
        # Realistic NOE tolerance: lower bound max(2.0, d - 1.5), upper bound d + 1.5 + U(0, 1.5)
        d_lo = np.maximum(2.0, d_true - 1.5)
        d_hi = d_true + 1.5 + rng.uniform(0.0, 1.5, size=n_keep)
    else:
        nmr_pairs = np.zeros((0, 2), dtype=np.int64)
        d_lo = np.zeros(0, dtype=np.float64)
        d_hi = np.zeros(0, dtype=np.float64)
    e_nmr = NMRDistEnergy(nmr_pairs, d_lo, d_hi)

    # 2. SAXS Rg (GT C1' Rg perturbed by ±5% uniform noise, tolerance 0.5 A)
    pts_gt = gt_c[c1_valid].astype(np.float64)
    rg_true = float(np.sqrt(np.mean(np.sum((pts_gt - pts_gt.mean(axis=0, keepdims=True)) ** 2, axis=-1))))
    saxs_noise = float(rng.uniform(-0.05, 0.05))
    rg_obs = rg_true * (1.0 + saxs_noise)
    e_saxs = SAXSRgEnergy(c1_valid, rg_target=rg_obs, tolerance=0.5)

    # 3. Synthetic 8 A Cryo-EM density map (4 A grid around GT C1', sigma=8/2.355=3.40 A, +5% Gaussian noise)
    sigma_em = 8.0 / 2.355
    lo_b = pts_gt.min(axis=0) - 8.0
    hi_b = pts_gt.max(axis=0) + 8.0
    xs = np.arange(lo_b[0], hi_b[0] + 0.1, 4.0)
    ys = np.arange(lo_b[1], hi_b[1] + 0.1, 4.0)
    zs = np.arange(lo_b[2], hi_b[2] + 0.1, 4.0)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_all = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    # Keep grid points within 12 A of any C1' (compact box simulating masked Cryo-EM map)
    d2_all = np.sum((grid_all[:, None, :] - pts_gt[None, :, :]) ** 2, axis=-1)
    keep_g = np.min(d2_all, axis=-1) <= (12.0 ** 2)
    grid = grid_all[keep_g]
    rho_clean = np.exp(-0.5 * d2_all[keep_g] / (sigma_em * sigma_em)).sum(axis=-1)
    rho_noisy = np.maximum(0.0, rho_clean + rng.normal(0.0, 0.05 * float(np.max(rho_clean)), size=len(rho_clean)))
    e_em = MapOnlyAlignedCryoEMEnergy(grid, rho_noisy, atom_indices=c1_valid, sigma_angstrom=sigma_em)

    # 4. Noisy SHAPE/DMS 1D probing reactivity hint
    seq = rna_seq_str
    paired_gt = np.zeros(n_rna, dtype=bool)
    for i in range(n_rna):
        ci = int(c1_idx[i])
        if ci < 0 or not gt_m[ci]:
            continue
        for j in range(i + 4, n_rna):
            cj = int(c1_idx[j])
            if cj < 0 or not gt_m[cj]:
                continue
            if (seq[i], seq[j]) in WC_PAIRS:
                d_ij = float(np.linalg.norm(gt_c[ci] - gt_c[cj]))
                if 8.8 <= d_ij <= 12.2:
                    paired_gt[i] = True
                    paired_gt[j] = True
    react = np.where(
        paired_gt,
        np.clip(rng.normal(0.15, 0.15, size=n_rna), 0.0, 1.0),
        np.clip(rng.normal(0.75, 0.20, size=n_rna), 0.0, 1.0),
    )
    valid_r = np.asarray([(int(c1_idx[i]) >= 0 and bool(gt_m[int(c1_idx[i])])) for i in range(n_rna)], dtype=bool)
    e_react = ReactivityHintEnergy(c1_idx, seq, react, valid_mask=valid_r)

    return {
        "e_nmr": e_nmr,
        "nmr_meta": {"n_cand_lr12": len(cand_pairs), "n_sampled_10pct": int(n_keep)},
        "e_saxs": e_saxs,
        "saxs_meta": {"rg_true": round(rg_true, 3), "rg_obs": round(rg_obs, 3), "noise_frac": round(saxs_noise, 4)},
        "e_em": e_em,
        "em_meta": {"n_grid_voxels": int(len(grid)), "sigma_angstrom": round(sigma_em, 3), "noise_std_frac": 0.05},
        "e_react": e_react,
        "react_meta": {"n_valid_nt": int(valid_r.sum()), "gt_paired_frac": round(float(paired_gt[valid_r].mean()), 3) if valid_r.any() else 0.0},
    }


def main() -> None:
    t0 = time.perf_counter()
    sel_doc = json.loads((OUT_DIR / "selected_inner_train_16.json").read_text(encoding="utf-8"))
    selected = sel_doc["selected_16"]
    part2_set = set(sel_doc["part2_6_exp_hint_pdbs"])
    part3_set = set(sel_doc["part3_4_multiconf_pdbs"])

    # Hard anti-leakage assertion (ZERO f0/f2 overlap, strictly inner_train & pre-2025-07-01!)
    f0_pdbs = {json.loads(l)["pdb_id"].lower() for l in F0_JSONL.open() if l.strip()}
    f2_pdbs = {json.loads(l)["pdb_id"].lower() for l in F2_JSONL.open() if l.strip()}
    for r in selected:
        p = r["pdb_id"].lower()
        assert r["inner_val_v3_split"] == "inner_train", f"NON-INNER_TRAIN: {p}"
        assert p not in f0_pdbs and p not in f2_pdbs, f"VAL OVERLAP: {p}"
        assert r["release_date"] < "2025-07-01", f"POST-CUTOFF: {p}"
        assert r["oof_teacher"] in ("v3_fold0", "v3_fold1"), f"NON-OOF TEACHER: {p} -> {r['oof_teacher']}"

    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    device = torch.device("cuda:0")

    ban_list, ban_sha = pworker.load_ban_1692()
    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=None,
        banned_template_pdbs=ban_list,
        rna_msa_index_json=None,
        rna_msa_raw_dir=None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        rna_msa_drop_prob=1.0,
        rfm_drop_prob=1.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date="2025-06-30",
    )
    rfm_prov = RFMv3PriorProvider(
        mode="train_oof",
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=MC_FULL_ASM,
    )

    n_cycle, n_sample, n_step = 10, 5, 200
    with _fast_init():
        host, cfg, host_sha = load_frozen_protenix_host(
            "protenix_base_20250630_v1.0.0", device, n_cycle=n_cycle, n_sample=n_sample, n_step=n_step
        )
    cfg.use_msa = True
    cfg.use_rna_msa = False
    cfg.use_template = True
    model = UnifiedRNAProV3Model(host, use_rfm_branch=False, use_rnet2_branch=False, prediff_blocks=2)
    model.set_eval_mode()
    schedule = host.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)

    part1_records: List[Dict[str, Any]] = []
    part2_records: List[Dict[str, Any]] = []
    part3_records: List[Dict[str, Any]] = []

    for idx, rec in enumerate(selected, 1):
        pdb = rec["pdb_id"].lower()
        t_tgt = time.perf_counter()
        pkl_path = Path(rec["bioassembly_pkl"])
        bio = featurizer.load_bioassembly(pkl_path)
        samp = featurizer.build_sample(
            bio,
            domain=rec["domain"],
            slot_seed_tag=f"tfg_stress|{pdb}",
            crop_size=10000,
            full_max_tokens=10000,
            training=False,
            rnp_interface_safe_crop=False,
            force_rna_msa=False,
            include_gt_labels=False,
        )
        ifd_raw = dict(samp["input_feature_dict"])
        ifd_raw.pop("bond_mask", None)
        ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(ifd_raw, device)))
        L = len(ifd["token_index"])
        A = len(ifd["ref_pos"])
        rna_tok = extract_rna_token_mask(ifd, L)
        chain = ifd["asym_id"]
        mc = host.msa_module.msa_configs
        msa_tape = MSADrawTape(len(ifd["msa"]), n_cycle, f"TFG_STRESS|{pdb}|RNA_MSA_OFF", mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
        diff_tape = DiffusionTape(n_sample, A, n_step, f"TFG_STRESS|{pdb}")

        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond={"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False})
            s_in, s_star, z_st = model.forward_trunk(
                ifd, ctx, n_cycle=n_cycle, train_grad=False, use_bf16_trunk=False,
                depth_feat=0.0, msa_tape=msa_tape, chunk_size=None, rnet2_cond=None,
            )
            z_diff = model.refine_pair(z_st, rna_tok, ctx)
            pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff, False)
            p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

        # Inference-only topology + STRICT OOF zero-MSA RFM-v3 prior (v3_fold0 / v3_fold1 ONLY!)
        topo = load_inference_topology_from_bioassembly(pkl_path, pdb)
        atom_chain = topo.token_asym_id[topo.atom_to_token]
        rfm_cond = rfm_prov.build_cond(
            pdb_id=pdb,
            orig_n_rna_chains=topo.orig_n_rna_chains,
            n_tokens=topo.n_tokens,
            token_is_rna=topo.token_is_rna,
            token_asym_id=topo.token_asym_id,
            token_entity_seq_sha=topo.token_entity_seq_sha,
            token_orig_res_pos=topo.token_orig_res_pos,
            enabled=True,
            slot_tag=f"tfg_stress|{pdb}",
            p_corrupt=0.0,
        )
        psrc = str(rfm_cond.get("prior_source", "none"))
        assert rfm_cond["rna_2d_available"], f"Missing OOF RFM-v3 on {pdb} ({psrc})!"
        assert ("v3_fold0" in psrc) or ("v3_fold1" in psrc), f"NON-OOF LEAK on {pdb}: {psrc}!"
        assert "v3_train_full" not in psrc, f"FORBIDDEN train_full on inner_train {pdb}: {psrc}!"
        rt = topo.rna_token_indices
        p_rfm = rfm_cond["rfm_pair"].numpy()[np.ix_(rt, rt, [0])][:, :, 0]
        v_rfm = rfm_cond["rfm_valid"].numpy()[np.ix_(rt, rt)]

        # Build physical + OOF RFM-v3 kernels
        e_clash = ClashEnergy(topo.atom_to_token, atom_chain, d_cut=2.05)
        e_o3p = O3PEnergy(topo.covalent_o3p_pairs, d_lo=1.52, d_hi=1.69)
        e_rfm2d = RFMv3Pair2DEnergy.from_rfm_prob_matrix(
            p_rfm, v_rfm, topo.c1p_atom_idx, base_heavy_atoms=topo.base_heavy_atoms, p_min=0.50, hb_weight=0.35
        )
        n_rfm_pairs = int(len(e_rfm2d._pairs_np))

        # Load GT labels ONLY for scoring (and ONLY for noisy experimental constraint synthesis in Part 2!)
        ta, aa = bio["token_array"], bio["atom_array"]
        feat_gt = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
        ifd_gt = feat_gt.get_all_input_features()
        labels_gt = feat_gt.get_labels()
        o3p_gt = extract_o3p_covalent_and_legacy(ta, aa, training=False)
        gt_c = _np(labels_gt["coordinate"]).astype(np.float32)
        gt_m = _np(labels_gt["coordinate_mask"]).astype(np.float32) > 0.5
        is_rna_np = _np(ifd_gt["is_rna"]).astype(bool)
        is_prot_np = _np(ifd_gt["is_protein"]).astype(bool)
        is_nuc_np = is_rna_np | _np(ifd_gt["is_dna"]).astype(bool)
        a2t_np = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
        ch_np = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t_np]
        cov_o3p = o3p_gt["covalent_o3p_pairs"].numpy()
        c1_idx_gt = np.asarray(o3p_gt["atom_indices"]["C1p"], dtype=np.int64)
        c1_valid = c1_idx_gt[(c1_idx_gt >= 0) & gt_m[np.maximum(c1_idx_gt, 0)]]

        def _run_arm(guide: Optional[CompositeTFGGuide]) -> Tuple[Dict[str, Any], float, float]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ta_s = time.perf_counter()
            with torch.autocast(device_type="cuda", enabled=False):
                xyz = sample_diffusion_taped_tfg(host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape, guide=guide)
            dt_s = round(time.perf_counter() - ta_s, 2)
            pk_g = round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 3)
            xyz_np = xyz.detach().cpu().float().numpy()
            assert np.isfinite(xyz_np).all(), f"Non-finite coords on {pdb}!"
            ev = _eval_draws(xyz_np, gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)
            del xyz
            return ev, dt_s, pk_g

        # ===== PART 1: 3-Arm Physical + OOF RFM-v3 2D Benchmark (ALL 16 targets) =====
        guide_arm1 = CompositeTFGGuide(
            terms=[
                WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                WeightedTermSpec(e_o3p, weight=2.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
            ],
            step_size=0.35, max_atom_step=0.20, max_rms_step=0.10,
            final_polish_steps=30, final_polish_lr=0.25,
            final_polish_terms=[WeightedTermSpec(e_clash, weight=1.5), WeightedTermSpec(e_o3p, weight=3.0)],
        )
        guide_arm2 = CompositeTFGGuide(
            terms=[
                WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                WeightedTermSpec(e_o3p, weight=2.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                WeightedTermSpec(e_rfm2d, weight=0.25, sigma_min=0.15, sigma_max=10.0, ramp_frac=0.20),
            ],
            step_size=0.35, max_atom_step=0.25, max_rms_step=0.12,
            final_polish_steps=30, final_polish_lr=0.25,
            final_polish_terms=[WeightedTermSpec(e_clash, weight=1.5), WeightedTermSpec(e_o3p, weight=3.0)],
        )

        ev0, s0, pk0 = _run_arm(None)
        ev1, s1, pk1 = _run_arm(guide_arm1)
        ev2, s2, pk2 = _run_arm(guide_arm2)

        p1_row = {
            "pdb_id": pdb,
            "domain": rec["domain"],
            "method": rec["method"],
            "n_tokens": int(L),
            "n_atoms": int(A),
            "n_rna_tokens": int(rec["n_rna_tokens"]),
            "n_rna_chains": int(rec["n_rna_chains"]),
            "oof_prior_source": psrc,
            "n_rfm_pairs_ge05": n_rfm_pairs,
            "raw_lt_075": bool(ev0["mean5"]["rna_lddt"] < 0.75),
            "raw_clash_gt_0005": bool(ev0["mean5"]["clash"] > 0.005),
            "Arm0_RAW": {**ev0, "seconds": s0, "peak_alloc_gib": pk0},
            "Arm1_TFG_Clash_O3P": {**ev1, "seconds": s1, "peak_alloc_gib": pk1},
            "Arm2_TFG_Clash_O3P_OOF_RFMv3": {**ev2, "seconds": s2, "peak_alloc_gib": pk2},
        }
        part1_records.append(p1_row)
        print(
            f"[P1 {idx:2d}/16] {pdb} [{rec['domain']:3s} L={L:3d} nc={rec['n_rna_chains']} p={n_rfm_pairs:2d}] "
            f"RAW: lddt={ev0['mean5']['rna_lddt']:.4f} cl={ev0['mean5']['clash']:.5f} | "
            f"A1: lddt={ev1['mean5']['rna_lddt']:.4f} cl={ev1['mean5']['clash']:.5f} o3p={ev1['mean5']['o3p_bad']:.4f} | "
            f"A2: lddt={ev2['mean5']['rna_lddt']:.4f} cl={ev2['mean5']['clash']:.5f} sf1={ev0['mean5']['rfm2d_soft_f1']:.3f}->{ev2['mean5']['rfm2d_soft_f1']:.3f}",
            flush=True,
        )

        # ===== PART 2: 4 Noisy Experimental Constraint Modalities (6 hard RNAs) =====
        if pdb in part2_set:
            # Extract 1-letter RNA sequence cleanly from bioassembly atom_array res_name (inference-only!)
            res_names = aa.res_name
            rna_letters = []
            for ti_rna, ci_a in zip(topo.rna_token_indices, topo.c1p_atom_idx):
                if int(ci_a) >= 0:
                    rn = str(res_names[int(ci_a)]).strip().upper()
                else:
                    a_idxs = np.flatnonzero(topo.atom_to_token == int(ti_rna))
                    rn = str(res_names[int(a_idxs[0])]).strip().upper() if len(a_idxs) else "N"
                if rn in ("A", "C", "G", "U"):
                    rna_letters.append(rn)
                elif rn in ("DA", "RA", "ADE"):
                    rna_letters.append("A")
                elif rn in ("DC", "RC", "CYT"):
                    rna_letters.append("C")
                elif rn in ("DG", "RG", "GUA"):
                    rna_letters.append("G")
                elif rn in ("DT", "RU", "URA", "T"):
                    rna_letters.append("U")
                else:
                    rna_letters.append("N")
            rna_seq_str = "".join(rna_letters)
            exp_c = _build_noisy_exp_constraints(pdb, gt_c, gt_m, topo, rna_seq_str, c1_valid)
            n_rna_nt = float(max(len(c1_valid), 1))
            w_nmr = float(max(exp_c["nmr_meta"]["n_sampled_10pct"], 1)) * 0.65
            w_saxs = n_rna_nt * 0.50
            w_em = n_rna_nt * 4.50
            w_react = n_rna_nt * 1.50

            mod_specs = [
                ("Mod1_NMR_NOE", WeightedTermSpec(exp_c["e_nmr"], weight=w_nmr, sigma_min=0.3, sigma_max=22.0, ramp_frac=0.15)),
                ("Mod2_SAXS_Rg", WeightedTermSpec(exp_c["e_saxs"], weight=w_saxs, sigma_min=0.3, sigma_max=22.0, ramp_frac=0.15)),
                ("Mod3_CryoEM_8A", WeightedTermSpec(exp_c["e_em"], weight=w_em, sigma_min=0.5, sigma_max=22.0, ramp_frac=0.15)),
                ("Mod4_SHAPE_DMS", WeightedTermSpec(exp_c["e_react"], weight=w_react, sigma_min=0.2, sigma_max=12.0, ramp_frac=0.15)),
            ]
            mod_res: Dict[str, Any] = {
                "pdb_id": pdb,
                "n_tokens": int(L),
                "n_rna_chains": int(rec["n_rna_chains"]),
                "method": rec["method"],
                "constraint_meta": {
                    "nmr": exp_c["nmr_meta"],
                    "saxs": exp_c["saxs_meta"],
                    "cryoem": exp_c["em_meta"],
                    "shape": exp_c["react_meta"],
                },
                "Arm0_RAW": p1_row["Arm0_RAW"]["mean5"],
                "Arm1_TFG_Clash_O3P": p1_row["Arm1_TFG_Clash_O3P"]["mean5"],
            }
            line_bits = [f"RAW={ev0['mean5']['rna_lddt']:.4f}"]
            for mname, mspec in mod_specs:
                g_mod = CompositeTFGGuide(
                    terms=[
                        WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                        WeightedTermSpec(e_o3p, weight=2.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                        mspec,
                    ],
                    step_size=0.35, max_atom_step=0.45, max_rms_step=0.25,
                    final_polish_steps=30, final_polish_lr=0.25,
                    final_polish_terms=[WeightedTermSpec(e_clash, weight=1.5), WeightedTermSpec(e_o3p, weight=3.0)],
                )
                evm, sm, pkm = _run_arm(g_mod)
                mod_res[mname] = {**evm, "seconds": sm, "peak_alloc_gib": pkm}
                dl = evm["mean5"]["rna_lddt"] - ev0["mean5"]["rna_lddt"]
                line_bits.append(f"{mname.split('_')[1]}={evm['mean5']['rna_lddt']:.4f}({dl:+.4f},cl={evm['mean5']['clash']:.4f})")
            part2_records.append(mod_res)
            print(f"  [P2 EXP {pdb}] " + " | ".join(line_bits), flush=True)

        # ===== PART 3: Multi-Conformer Branch Repulsion (4 flexible / multi-chain RNAs) =====
        if pdb in part3_set:
            n_rna_nt = float(max(len(c1_valid), 1))
            e_repel = MultiConformerRepulsionEnergy(topo.c1p_atom_idx, margin_angstrom=3.5)
            g_mc = CompositeTFGGuide(
                terms=[
                    WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                    WeightedTermSpec(e_o3p, weight=2.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                    WeightedTermSpec(e_repel, weight=n_rna_nt * 0.85, sigma_min=0.8, sigma_max=25.0, ramp_frac=0.15),
                ],
                step_size=0.35, max_atom_step=0.45, max_rms_step=0.25,
                final_polish_steps=30, final_polish_lr=0.25,
                final_polish_terms=[WeightedTermSpec(e_clash, weight=1.5), WeightedTermSpec(e_o3p, weight=3.0)],
            )
            ev_mc, s_mc, pk_mc = _run_arm(g_mc)
            p3_row = {
                "pdb_id": pdb,
                "n_tokens": int(L),
                "n_rna_chains": int(rec["n_rna_chains"]),
                "Arm0_RAW": {"mean5": ev0["mean5"], "oracle5": ev0["oracle5"], "seconds": s0, "peak_alloc_gib": pk0},
                "TFG_MultiConf_Repel": {**ev_mc, "seconds": s_mc, "peak_alloc_gib": pk_mc},
            }
            part3_records.append(p3_row)
            print(
                f"  [P3 MC {pdb} nc={rec['n_rna_chains']}] "
                f"pwRMSD: {ev0['mean5']['pairwise_c1_rmsd_mean']:.2f}->{ev_mc['mean5']['pairwise_c1_rmsd_mean']:.2f}A (max {ev0['mean5']['pairwise_c1_rmsd_max']:.2f}->{ev_mc['mean5']['pairwise_c1_rmsd_max']:.2f}A) | "
                f"clash0={ev_mc['mean5']['clash_zero_frac']*100:.0f}% o3p0={ev_mc['mean5']['o3p_zero_frac']*100:.0f}% | "
                f"Oracle lDDT: {ev0['oracle5']['rna_lddt']:.4f}->{ev_mc['oracle5']['rna_lddt']:.4f}",
                flush=True,
            )

        del ifd, s_in, s_star, z_st, z_diff, pair_z, p_lm, c_l
        torch.cuda.empty_cache()

    # ===== AGGREGATE SUMMARIES =====
    def _agg_p1(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        out: Dict[str, Any] = {"n": len(sub)}
        for arm in ("Arm0_RAW", "Arm1_TFG_Clash_O3P", "Arm2_TFG_Clash_O3P_OOF_RFMv3"):
            out[arm] = {
                "mean_rna_lddt": round(float(np.mean([r[arm]["mean5"]["rna_lddt"] for r in sub])), 5),
                "mean_c1_lddt": round(float(np.mean([r[arm]["mean5"]["c1_lddt"] for r in sub])), 5),
                "mean_rna_tm": round(float(np.mean([r[arm]["mean5"]["rna_tm"] for r in sub])), 5),
                "mean_c1_rmsd": round(float(np.mean([r[arm]["mean5"]["c1_rmsd"] for r in sub])), 4),
                "mean_clash": round(float(np.mean([r[arm]["mean5"]["clash"] for r in sub])), 6),
                "clash_gt_0005_draw_frac": round(float(np.mean([r[arm]["mean5"]["clash_gt_0005_frac"] for r in sub])), 4),
                "clash_zero_draw_frac": round(float(np.mean([r[arm]["mean5"]["clash_zero_frac"] for r in sub])), 4),
                "mean_o3p_bad": round(float(np.mean([r[arm]["mean5"]["o3p_bad"] for r in sub])), 6),
                "o3p_zero_draw_frac": round(float(np.mean([r[arm]["mean5"]["o3p_zero_frac"] for r in sub])), 4),
                "mean_rfm2d_soft_f1": round(float(np.mean([r[arm]["mean5"]["rfm2d_soft_f1"] for r in sub])), 5),
                "mean_seconds": round(float(np.mean([r[arm]["seconds"] for r in sub])), 2),
                "max_peak_alloc_gib": round(float(np.max([r[arm]["peak_alloc_gib"] for r in sub])), 3),
            }
        return out

    p1_summary = {
        "ALL_16": _agg_p1(part1_records),
        "HARD_RAW_LT_075": _agg_p1([r for r in part1_records if r["raw_lt_075"]]),
        "HIGH_CLASH_GT_0005": _agg_p1([r for r in part1_records if r["raw_clash_gt_0005"]]),
        "MULTICHAIN_RNA": _agg_p1([r for r in part1_records if r["n_rna_chains"] > 1]),
    }

    p2_summary: Dict[str, Any] = {"n_targets": len(part2_records)}
    for k in ("Arm0_RAW", "Arm1_TFG_Clash_O3P", "Mod1_NMR_NOE", "Mod2_SAXS_Rg", "Mod3_CryoEM_8A", "Mod4_SHAPE_DMS"):
        def _g(r, m):
            return r[k][m] if k in ("Arm0_RAW", "Arm1_TFG_Clash_O3P") else r[k]["mean5"][m]
        p2_summary[k] = {
            "mean_rna_lddt": round(float(np.mean([_g(r, "rna_lddt") for r in part2_records])), 5),
            "mean_c1_lddt": round(float(np.mean([_g(r, "c1_lddt") for r in part2_records])), 5),
            "mean_rna_tm": round(float(np.mean([_g(r, "rna_tm") for r in part2_records])), 5),
            "mean_c1_rmsd": round(float(np.mean([_g(r, "c1_rmsd") for r in part2_records])), 4),
            "mean_clash": round(float(np.mean([_g(r, "clash") for r in part2_records])), 6),
            "clash_zero_draw_frac": round(float(np.mean([_g(r, "clash_zero_frac") for r in part2_records])), 4),
            "o3p_zero_draw_frac": round(float(np.mean([_g(r, "o3p_zero_frac") for r in part2_records])), 4),
        }
        p2_summary[k]["delta_rna_lddt_vs_RAW"] = round(p2_summary[k]["mean_rna_lddt"] - p2_summary["Arm0_RAW"]["mean_rna_lddt"], 5)

    p3_summary = {
        "n_targets": len(part3_records),
        "Arm0_RAW": {
            "mean_pw_c1_rmsd": round(float(np.mean([r["Arm0_RAW"]["mean5"]["pairwise_c1_rmsd_mean"] for r in part3_records])), 4),
            "max_pw_c1_rmsd_mean": round(float(np.mean([r["Arm0_RAW"]["mean5"]["pairwise_c1_rmsd_max"] for r in part3_records])), 4),
            "clash_zero_draw_frac": round(float(np.mean([r["Arm0_RAW"]["mean5"]["clash_zero_frac"] for r in part3_records])), 4),
            "o3p_zero_draw_frac": round(float(np.mean([r["Arm0_RAW"]["mean5"]["o3p_zero_frac"] for r in part3_records])), 4),
            "mean5_rna_lddt": round(float(np.mean([r["Arm0_RAW"]["mean5"]["rna_lddt"] for r in part3_records])), 5),
            "oracle5_rna_lddt": round(float(np.mean([r["Arm0_RAW"]["oracle5"]["rna_lddt"] for r in part3_records])), 5),
        },
        "TFG_MultiConf_Repel": {
            "mean_pw_c1_rmsd": round(float(np.mean([r["TFG_MultiConf_Repel"]["mean5"]["pairwise_c1_rmsd_mean"] for r in part3_records])), 4),
            "max_pw_c1_rmsd_mean": round(float(np.mean([r["TFG_MultiConf_Repel"]["mean5"]["pairwise_c1_rmsd_max"] for r in part3_records])), 4),
            "clash_zero_draw_frac": round(float(np.mean([r["TFG_MultiConf_Repel"]["mean5"]["clash_zero_frac"] for r in part3_records])), 4),
            "o3p_zero_draw_frac": round(float(np.mean([r["TFG_MultiConf_Repel"]["mean5"]["o3p_zero_frac"] for r in part3_records])), 4),
            "mean5_rna_lddt": round(float(np.mean([r["TFG_MultiConf_Repel"]["mean5"]["rna_lddt"] for r in part3_records])), 5),
            "oracle5_rna_lddt": round(float(np.mean([r["TFG_MultiConf_Repel"]["oracle5"]["rna_lddt"] for r in part3_records])), 5),
        },
    }

    report = {
        "split_scope": "STRICT_INNER_TRAIN_ONLY_ZERO_F0_F1_F2_D_E",
        "oof_policy": "STRICT_OOF_V3_FOLD0_OR_V3_FOLD1_ZERO_TRAIN_FULL",
        "device": torch.cuda.get_device_name(device),
        "host_sha256": host_sha,
        "ban_1692_sha256": ban_sha,
        "n_cycle": n_cycle,
        "n_sample": n_sample,
        "n_step": n_step,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "part1_summary": p1_summary,
        "part2_summary": p2_summary,
        "part3_summary": p3_summary,
        "part1_records": part1_records,
        "part2_records": part2_records,
        "part3_records": part3_records,
    }
    json_p = OUT_DIR / "phase2_tfg_stress_report.json"
    json_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Build human-readable Chinese Markdown report
    md = [
        "# Phase 2 可微 TFG 深度压测报告（严格 `inner_train`-Only + OOF `v3_fold0/fold1` 先验）",
        "",
        f"- **严格防泄露范围**：全部 `16` 个压测靶标均取自 `inner_train.jsonl`（与 `f0/f1/f2/D/E` **零重叠**，`release_date < 2025-07-01`），且零 MSA `RFMcoFold-v3` 先验严格限定为 **OOF `v3_fold0` / `v3_fold1`**（严禁使用 `v3_train_full`）。",
        f"- **锁参环境**：`{report['device']}` · FP32（`TF32=False`, Math SDPA, 确定性）· `n_cycle={n_cycle}, n_sample={n_sample}, n_step={n_step}` · 零修改 `Protenix_v3` · 总耗时 `{report['elapsed_s']}s`。",
        "",
        "## 一、Part 1：16 靶物理约束 + OOF `RFM-v3` 2D 三臂对比（`S=5`）",
        "",
        "| 子集 (`N`) | 臂名 | Mean-5 RNA lDDT | Mean-5 C1' lDDT | Mean-5 TM | Mean-5 Clash | Clash `>0.005` 抽样率 | Clash `==0` 率 | O3'-P `==0` 率 | `RFM-v3` Soft-F1 | 均耗时 / 峰显存 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sname, sdict in p1_summary.items():
        if sdict["n"] == 0:
            continue
        for arm in ("Arm0_RAW", "Arm1_TFG_Clash_O3P", "Arm2_TFG_Clash_O3P_OOF_RFMv3"):
            a = sdict[arm]
            md.append(
                f"| `{sname}` (`{sdict['n']}`) | `{arm}` | **{a['mean_rna_lddt']:.4f}** | {a['mean_c1_lddt']:.4f} | {a['mean_rna_tm']:.4f} | "
                f"`{a['mean_clash']:.5f}` | `{a['clash_gt_0005_draw_frac']*100:.1f}%` | `{a['clash_zero_draw_frac']*100:.1f}%` | "
                f"`{a['o3p_zero_draw_frac']*100:.1f}%` | {a['mean_rfm2d_soft_f1']:.4f} | `{a['mean_seconds']}s / {a['max_peak_alloc_gib']}G` |"
            )

    md += [
        "",
        "### Part 1 逐靶明细（诚实披露全部正/负结果）",
        "",
        "| PDB | 域/法 | L / 链数 | OOF 教师 (`p>=0.5`对) | RAW lDDT / Clash | Arm1 lDDT / Clash / O3'P | Arm2 lDDT (Δ) / Clash / Soft-F1 |",
        "|---|---|---|---:|---|---|---|",
    ]
    for r in part1_records:
        a0, a1, a2 = r["Arm0_RAW"]["mean5"], r["Arm1_TFG_Clash_O3P"]["mean5"], r["Arm2_TFG_Clash_O3P_OOF_RFMv3"]["mean5"]
        dl2 = a2["rna_lddt"] - a0["rna_lddt"]
        md.append(
            f"| `{r['pdb_id']}` | `{r['domain']}/{r['method']}` | `{r['n_tokens']}` / `{r['n_rna_chains']}ch` | `{r['oof_prior_source'].split('_')[-1]}` (`{r['n_rfm_pairs_ge05']}`) | "
            f"`{a0['rna_lddt']:.4f}` / `{a0['clash']:.5f}` | `{a1['rna_lddt']:.4f}` / `{a1['clash']:.5f}` / `{a1['o3p_bad']:.4f}` | "
            f"`{a2['rna_lddt']:.4f}` (`{dl2:+.4f}`) / `{a2['clash']:.5f}` / `{a0['rfm2d_soft_f1']:.3f}→{a2['rfm2d_soft_f1']:.3f}` |"
        )

    md += [
        "",
        "## 二、Part 2：四大带噪实验约束模态模拟压测（`6` 条困难 RNA，`S=5`）",
        "",
        "| 模态臂 | Mean-5 RNA lDDT (`Δ vs RAW`) | Mean-5 C1' lDDT | Mean-5 TM | Mean-5 C1' RMSD (Å) | Mean-5 Clash | Clash `==0` 率 | O3'-P `==0` 率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("Arm0_RAW", "Arm1_TFG_Clash_O3P", "Mod1_NMR_NOE", "Mod2_SAXS_Rg", "Mod3_CryoEM_8A", "Mod4_SHAPE_DMS"):
        a = p2_summary[k]
        md.append(
            f"| `{k}` | **{a['mean_rna_lddt']:.4f}** (`{a['delta_rna_lddt_vs_RAW']:+.4f}`) | {a['mean_c1_lddt']:.4f} | {a['mean_rna_tm']:.4f} | "
            f"{a['mean_c1_rmsd']:.2f} | `{a['mean_clash']:.5f}` | `{a['clash_zero_draw_frac']*100:.1f}%` | `{a['o3p_zero_draw_frac']*100:.1f}%` |"
        )

    md += [
        "",
        "## 三、Part 3：多构象分叉排斥采样压测（`4` 条多链/柔性 RNA，`S=5`）",
        "",
        "| 臂名 | 样本间成对 C1' RMSD 均值 (Å) | 样本间最大 C1' RMSD 均值 (Å) | Clash `==0` 认证率 | O3'-P `==0` 认证率 | Mean-5 RNA lDDT | Oracle-5 RNA lDDT |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("Arm0_RAW", "TFG_MultiConf_Repel"):
        a = p3_summary[k]
        md.append(
            f"| `{k}` | **{a['mean_pw_c1_rmsd']:.2f}** | **{a['max_pw_c1_rmsd_mean']:.2f}** | "
            f"`{a['clash_zero_draw_frac']*100:.1f}%` | `{a['o3p_zero_draw_frac']*100:.1f}%` | {a['mean5_rna_lddt']:.4f} | **{a['oracle5_rna_lddt']:.4f}** |"
        )

    md_p = OUT_DIR / "REPORT_PHASE2_TFG_STRESS.md"
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[TASK B COMPLETE] Saved -> {json_p} & {md_p} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
