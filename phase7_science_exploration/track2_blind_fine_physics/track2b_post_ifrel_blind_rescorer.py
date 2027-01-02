#!/usr/bin/env python3
"""Track 2B (100% Pure Blind, CPU-Only): Post-Induced-Fit-Relaxation All-Atom Biophysical Re-Scoring.

Tests the mechanistic hypothesis from Track 2:
  Pre-relaxation scoring of 512 FFT modes suffered from Apo-Jaw Steric Lockout (T4b anti-correlated -0.0825).
  Opening the collapsed apo-jaw on a diverse blind union pool of 24 top FFT modes per target (5 x 24 = 120
  complexes, ZERO native leakage!) allows evaluating true post-relaxation all-atom H-bonds, planar pi / Arg
  cation-pi stacking, screened electrostatics, buried surface area, AND elastic pocket-opening work!
  Also exports Top-5 diverse post-IF-relaxed blind basins per target for Track 1D Multi-Basin MaskZ SDEdit!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
T2_DIR = SCI_DIR / "track2_blind_fine_physics"
OUT_DIR = T2_DIR / "out_track2b_post_ifrel"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "cifs").mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("C6", "T06", "9KBY"),
    ("C6", "T07", "21CB"),
    ("C6", "T08", "9M7U"),
    ("C6", "T04", "9VVA"),
    ("C5", "T09", "9XZQ"),
]


def _select_blind_union_24(fine: Dict[str, np.ndarray], n_total: int = 24) -> List[int]:
    """Strictly blind (zero native leakage!) diverse union of top modes across 4 first-principles signals."""
    keys = ["Comp2_FinePlusTherm", "T2_pi_stack", "T5a_basin_entropy", "T5b_fft_z", "T3_elec_total", "T4a_surf_buried"]
    ranks = [np.argsort(-np.asarray(fine[k], dtype=np.float64)).tolist() for k in keys]
    chosen: List[int] = []
    seen = set()
    ptr = 0
    while len(chosen) < n_total:
        added_any = False
        for r in ranks:
            if ptr < len(r):
                idx = int(r[ptr])
                if idx not in seen:
                    seen.add(idx)
                    chosen.append(idx)
                    added_any = True
                    if len(chosen) >= n_total:
                        break
        if not added_any:
            break
        ptr += 1
    return chosen


def _score_post_ifrel_physics(
    xyz_pre: np.ndarray,
    xyz_post: np.ndarray,
    pred: Dict[str, Any],
    p_rings: Any,
    r_rings: Any,
) -> Dict[str, float]:
    """Compute zero-parameter all-atom biophysical features on an OPEN-JAW post-IF-relaxed complex."""
    sys.path.insert(0, str(SCI_DIR / "track1_diffusion_steering"))
    import run_track1c_campaign as t1c

    p_idx = np.where(pred["is_prot"])[0]
    r_idx = np.where(pred["is_rna"])[0]
    P = xyz_post[p_idx].astype(np.float64)
    R = xyz_post[r_idx].astype(np.float64)

    # Bounding-box prefilter for fast O(interface) pairwise distances on 16k-atom proteins
    r_min = R.min(axis=0) - 10.5
    r_max = R.max(axis=0) + 10.5
    p_near_mask = np.all((P >= r_min) & (P <= r_max), axis=1)
    p_sub = p_idx[p_near_mask]
    if len(p_sub) == 0:
        return {
            "t2_pi_post": 0.0, "n_hb_post": 0.0, "neg_dh_post": 0.0,
            "n_cont_post": 0.0, "neg_strain": 0.0, "neg_c20_post": 0.0,
            "c15_post": 0, "c20_post": 0, "strain_rms_A": 0.0,
        }

    Ps = xyz_post[p_sub].astype(np.float64)
    D = np.sqrt(((Ps[:, None, :] - R[None, :, :]) ** 2).sum(axis=-1) + 1e-12)
    c15_post = int((D < 1.5).sum())
    c20_post = int((D < 2.0).sum())

    # 1. Post-relaxation planar aromatic pi + Arg cation-pi (exact ring geometry!)
    t2_pi_post = float(t1c.compute_t2_pi_stack_score(xyz_post, p_rings, r_rings, c15_clashes=c15_post))

    # 2. Post-relaxation clash-excluded polar H-bonds (N/O pairs in [2.35, 3.55] A)
    p_pol = np.isin(pred["element"][p_sub], ["N", "O"])
    r_pol = np.isin(pred["element"][r_idx], ["N", "O"])
    if p_pol.any() and r_pol.any():
        Dp = D[np.ix_(p_pol, r_pol)]
        n_hb_post = float(((Dp >= 2.35) & (Dp <= 3.55)).sum())
    else:
        n_hb_post = 0.0

    # 3. Screened Debye-Huckel electrostatics (lambda = 8.0 A, r_soft = 3.0 A) on open-jaw interface
    p_rn = pred["res_name"][p_sub]
    p_an = pred["atom_name"][p_sub]
    q_p = np.zeros(len(p_sub), dtype=np.float64)
    q_p[(p_rn == "ARG") & np.isin(p_an, ["NH1", "NH2"])] = +0.5
    q_p[(p_rn == "LYS") & (p_an == "NZ")] = +1.0
    q_p[(p_rn == "HIS") & np.isin(p_an, ["ND1", "NE2"])] = +0.2
    q_p[(p_rn == "ASP") & np.isin(p_an, ["OD1", "OD2"])] = -0.5
    q_p[(p_rn == "GLU") & np.isin(p_an, ["OE1", "OE2"])] = -0.5
    r_an = pred["atom_name"][r_idx]
    q_r = np.zeros(len(r_idx), dtype=np.float64)
    q_r[np.isin(r_an, ["OP1", "OP2"])] = -0.5

    pm = np.abs(q_p) > 0
    rm = np.abs(q_r) > 0
    if pm.any() and rm.any():
        Dq = D[np.ix_(pm, rm)]
        r_eff = np.sqrt(Dq * Dq + 9.0)
        E_dh = float(((q_p[pm, None] * q_r[None, rm]) * np.exp(-r_eff / 8.0) / r_eff).sum())
        neg_dh_post = -E_dh
    else:
        neg_dh_post = 0.0

    # 4. Clean non-clashing interface burial (contacts in [2.6, 5.0] A)
    n_cont_post = float(((D >= 2.6) & (D <= 5.0)).sum())

    # 5. Elastic pocket-opening strain (RMS displacement paid during IF-Relax across mobile atoms)
    disp = np.linalg.norm(xyz_post - xyz_pre, axis=-1)
    mob = disp > 0.05
    strain_rms = float(np.sqrt(np.mean(disp[mob] ** 2))) if mob.any() else 0.0
    strain_l2 = float(np.sum(disp ** 2))

    return {
        "t2_pi_post": round(t2_pi_post, 4),
        "n_hb_post": round(n_hb_post, 2),
        "neg_dh_post": round(neg_dh_post, 4),
        "n_cont_post": round(n_cont_post, 2),
        "neg_strain": round(-math.log1p(strain_l2), 4),
        "neg_c20_post": round(-float(c20_post), 2),
        "c15_post": c15_post,
        "c20_post": c20_post,
        "strain_rms_A": round(strain_rms, 4),
    }


def _relax_one_worker(task: Tuple[str, str, str, int]) -> Dict[str, Any]:
    """Worker process: reconstruct docked pose, run Stage-2 IF-Relax on CPU, compute post-IF physics."""
    import math
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, str(SCI_DIR))
    sys.path.insert(0, str(SCI_DIR / "track1_diffusion_steering"))
    import exp1_gpu_exact as e1
    import exp7_unified_softcore_lie_and_induced_fit as e7
    import run_track1c_campaign as t1c
    import steer_protenix_rnp as st

    coh, tid, pdb, m_idx = task
    t0 = time.perf_counter()
    z = np.load(SCI_DIR / "exp6_out/all512_modes" / f"{coh}_{tid}_{pdb}_all512_modes.npz", allow_pickle=True)
    # Load baseline predicted complex structure (from Exp 7 obs CIF so atom order matches all512!)
    obs_cif = SCI_DIR / "exp7_out/cifs" / f"{coh}_{tid}_{pdb}_obs.cif"
    pred = st.parse_clean_mmcif(obs_cif)

    xyz_base = pred["xyz"].astype(np.float64).copy()
    p_idx = np.where(pred["is_prot"])[0]
    r_idx = np.where(pred["is_rna"])[0]
    p_com = z["p_com"].astype(np.float64)
    r_com = z["r_com"].astype(np.float64)
    R_mat = z["rot"][m_idx].astype(np.float64)
    t_vec = z["trans"][m_idx].astype(np.float64)

    xyz_dock = xyz_base.copy()
    xyz_dock[p_idx] = xyz_base[p_idx] - p_com
    xyz_dock[r_idx] = (xyz_base[r_idx] - r_com) @ R_mat.T + t_vec

    xyz_rel, rel_info = e7.induced_fit_apo_jaw_relax_gpu(xyz_dock.astype(np.float32), pred, steps=200)
    p_rings, r_rings = t1c.build_pi_plane_index(pred)
    feats = _score_post_ifrel_physics(xyz_dock, xyz_rel, pred, p_rings, r_rings)

    # Save relaxed CIF cleanly for Official DockQ 2.1.3 & Track 1D Multi-Basin SDEdit!
    cif_path = OUT_DIR / "cifs" / f"{coh}_{tid}_{pdb}_m{m_idx:03d}_ifrel.cif"
    st.write_minimal_mmcif(cif_path, pred, xyz_rel, f"{pdb}_t2b_m{m_idx}")

    return {
        "cohort": coh, "tid": tid, "pdb": pdb, "mode_idx": m_idx,
        "pre_mode_dq": round(float(z["mode_dq"][m_idx]), 4),
        "fft_score": round(float(z["fft_score"][m_idx]), 3),
        "cluster_size": int(z["cluster_size"][m_idx]),
        "c15_pre": int(rel_info["c15_pre"]), "c15_post": int(rel_info["c15_post"]),
        "c20_pre": int(rel_info["c20_pre"]), "c20_post": int(rel_info["c20_post"]),
        "feats": feats,
        "cif": str(cif_path),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _zscore(arr: np.ndarray) -> np.ndarray:
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-9 else np.zeros_like(arr)


def main() -> None:
    import math
    t0 = time.perf_counter()
    tasks: List[Tuple[str, str, str, int]] = []
    chosen_map: Dict[str, List[int]] = {}
    for coh, tid, pdb in TARGETS:
        fine = dict(np.load(T2_DIR / "out" / f"{coh}_{tid}_{pdb}_all512_fine_features.npz", allow_pickle=True))
        m_list = _select_blind_union_24(fine, n_total=24)
        chosen_map[pdb] = m_list
        for m_idx in m_list:
            tasks.append((coh, tid, pdb, m_idx))

    print(f"[TRACK 2B] Relaxing & re-scoring {len(tasks)} blind FFT modes across 24 CPU workers (ZERO GPU)...", flush=True)
    results_by_pdb: Dict[str, List[Dict[str, Any]]] = {pdb: [] for _, _, pdb in TARGETS}
    with ProcessPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(_relax_one_worker, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            r = fut.result()
            results_by_pdb[r["pdb"]].append(r)
            done_n += 1
            if done_n % 20 == 0 or done_n == len(tasks):
                print(f"  completed {done_n}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Compute zero-parameter post-IF-relax composite scores strictly per target (ZERO native leakage!)
    summary_targets: List[Dict[str, Any]] = []
    for coh, tid, pdb in TARGETS:
        rows = sorted(results_by_pdb[pdb], key=lambda x: x["mode_idx"])
        fkeys = ["t2_pi_post", "n_hb_post", "neg_dh_post", "n_cont_post", "neg_strain", "neg_c20_post"]
        Z = {k: _zscore(np.asarray([r["feats"][k] for r in rows], dtype=np.float64)) for k in fkeys}
        z_fft = _zscore(np.asarray([r["fft_score"] for r in rows], dtype=np.float64))
        z_ent = _zscore(np.asarray([math.log1p(r["cluster_size"]) for r in rows], dtype=np.float64))

        # Pre-specified zero-parameter post-IF-relax blind selectors:
        #  P1_PostPi: pure post-IF planar pi + Arg cation-pi
        #  P2_PostFine4: equal-Z of (t2_pi_post, n_hb_post, neg_dh_post, n_cont_post)
        #  P3_PostThermo: P2_PostFine4 + neg_strain + z_ent (rewards open-jaw affinity per low strain + basin entropy!)
        scores = {
            "P1_PostPi": Z["t2_pi_post"],
            "P2_PostFine4": 0.25 * (Z["t2_pi_post"] + Z["n_hb_post"] + Z["neg_dh_post"] + Z["n_cont_post"]),
            "P3_PostThermo": (Z["t2_pi_post"] + Z["n_hb_post"] + Z["neg_dh_post"] + Z["n_cont_post"] + 0.5 * Z["neg_strain"] + 0.5 * z_ent) / 5.0,
            "P4_PostPiPlusEnt": 0.65 * Z["t2_pi_post"] + 0.35 * z_ent,
        }
        top1_sel = {}
        top5_sel = {}
        for sk, sv in scores.items():
            order = np.argsort(-sv).tolist()
            top1_sel[sk] = rows[order[0]]["mode_idx"]
            top5_sel[sk] = [rows[i]["mode_idx"] for i in order[:5]]

        # Save per-row scores
        for i, r in enumerate(rows):
            r["post_scores"] = {sk: round(float(sv[i]), 4) for sk, sv in scores.items()}

        summary_targets.append({
            "cohort": coh, "tid": tid, "pdb": pdb,
            "n_modes": len(rows),
            "top1_by_selector": top1_sel,
            "top5_by_selector": top5_sel,
            "c15_pre_total": sum(r["c15_pre"] for r in rows),
            "c15_post_total": sum(r["c15_post"] for r in rows),
            "modes": rows,
        })
        print(
            f"[T2B] {pdb} | c15: {summary_targets[-1]['c15_pre_total']}->{summary_targets[-1]['c15_post_total']} | "
            f"Top1 modes: P1={top1_sel['P1_PostPi']} P2={top1_sel['P2_PostFine4']} P3={top1_sel['P3_PostThermo']} P4={top1_sel['P4_PostPiPlusEnt']}",
            flush=True,
        )

    out_json = OUT_DIR / "track2b_post_ifrel_blind_results.json"
    out_json.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "targets": summary_targets}, indent=2) + "\n")
    print(f"\n[TRACK 2B DONE] Saved -> {out_json} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
