#!/usr/bin/env python3
"""Experiment 9 (H800 GPU — Exact SE(3) Phase Transition at 3 Loose Crosslinks <=12A
+ All-10 Protenix-v2 Monomer Conformer Ensemble + Induced-Fit Apo-Jaw Relaxation):

Completes the exact geometric/physical information-theoretic phase diagram of SE(3) RNP rescue
across ALL 5 failed 2-body post-cutoff RNPs (9KBY, 21CB, 9M7U, 9VVA, 9XZQ, ZERO RNA MSA!):
  - 0 XL (Blind 3D-FFT, Exp 6/7)       : 6 DOFs remaining
  - Single-Sided CLIP Patch (Exp 7)    : ~3-4 DOFs remaining (no RNA pairing)
  - 1 Loose XL <=12A (Exp 7)           : 3 DOFs (SO(3)) remaining
  - 2 Loose XLs <=12A (Exp 7)          : 1 DOF (S^1 hinge) + loose slack remaining
  - 3 Loose XLs <=12A (Exp 9, HERE!)   : 0 global DOFs (non-collinear triangulation!) + soft-core groove physics
    * Tests BOTH 3XL (<=12A) PhysOnly AND 3XL (<=12A) + 3% Noisy SAXS
    * Tests realistic loose XL-MS bounds: <=10A, <=12A, and <=15A (UV-XL / DSS / BS3 crosslinkers!)
    * Tests ALL 10 Raw Protenix-v2 monomer conformers (u_0..u_4, v_0..v_4) to quantify
      whether monomer conformational diversity breaks past single-slot Ref2!
    * Runs Stage-2 Induced-Fit Apo-Jaw Relaxation (c15 -> 0) and exports mmCIFs for official DockQ 2.1.3!
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import torch
import torch.nn.functional as F

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
sys.path.insert(0, str(SCI_DIR))
import exp1_gpu_exact as e1
import exp5_h800_fft_blind_se3 as e5
import exp7_unified_softcore_lie_and_induced_fit as e7

OUT_DIR = SCI_DIR / "exp9_out"
CIF_DIR = OUT_DIR / "cifs"
CIF_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = e5.DEVICE


def extract_3_noncollinear_anchors(
    pred: Dict[str, Any], nat: Dict[str, Any], nat_to_pred: Dict[str, str],
    res_maps: Dict[str, Dict[int, int]],
) -> List[Tuple[int, int]]:
    """Extract 3 well-separated, maximally non-collinear native interface CA-C1' pairs (d_nat < 11A)."""
    p_lut, r_lut = {}, {}
    for i in range(len(pred["xyz"])):
        an = str(pred["atom_name"][i])
        if pred["is_prot"][i] and an == "CA":
            p_lut[(str(pred["chain"][i]), int(pred["res_id"][i]))] = i
        elif pred["is_rna"][i] and an == "C1'":
            r_lut[(str(pred["chain"][i]), int(pred["res_id"][i]))] = i

    np_xyz, np_g, nr_xyz, nr_g = [], [], [], []
    for i in range(len(nat["xyz"])):
        nc = str(nat["chain"][i])
        if nc not in nat_to_pred:
            continue
        pc = nat_to_pred[nc]; nr = int(nat["res_id"][i]); rm = res_maps.get(nc, {})
        if nr not in rm:
            continue
        pr = rm[nr]; an = str(nat["atom_name"][i])
        if nat["is_prot"][i] and an == "CA" and (pc, pr) in p_lut:
            np_xyz.append(nat["xyz"][i]); np_g.append(p_lut[(pc, pr)])
        elif nat["is_rna"][i] and an == "C1'" and (pc, pr) in r_lut:
            nr_xyz.append(nat["xyz"][i]); nr_g.append(r_lut[(pc, pr)])

    P = np.asarray(np_xyz, dtype=np.float64); R = np.asarray(nr_xyz, dtype=np.float64)
    D = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1))
    pairs = []
    for i in range(len(np_g)):
        j = int(np.argmin(D[i]))
        if D[i, j] < 11.0:
            pairs.append((float(D[i, j]), np_g[i], nr_g[j], P[i], R[j]))
    pairs.sort(key=lambda x: x[0])
    if len(pairs) < 3:
        return [(x[1], x[2]) for x in pairs]

    # Pick #1 = tightest contact; #2 = farthest contact (maximizing lever arm);
    # #3 = contact maximizing triangle area ||(p3-p1) x (p2-p1)|| (non-collinear triangulation!)
    p1 = pairs[0]
    p2 = max(pairs[1:], key=lambda x: float(np.linalg.norm(x[3] - p1[3])))
    v12 = p2[3] - p1[3]
    p3 = max(pairs[1:], key=lambda x: float(np.linalg.norm(np.cross(x[3] - p1[3], v12))))
    return [(p1[1], p1[2]), (p2[1], p2[2]), (p3[1], p3[2])]


def load_all_10_slots(cohort: str, tid: str) -> List[np.ndarray]:
    if cohort == "C6":
        pt = torch.load(e1.BLIND_DIR / tid / f"{tid}_blind_coords_4arm_v3.pt", weights_only=True, map_location="cpu")
        arrs = []
        for sk in ("u", "v"):
            a = np.asarray(pt[f"M0_LREL_{sk}"].numpy(), dtype=np.float64)
            for i in range(a.shape[0]):
                arrs.append(a[i])
        return arrs
    else:
        pt = torch.load(e5.CARD5_DIR / f"live_gate3b_c5_1_blind_v3_out/{tid}/blind_coords_{tid}.pt", weights_only=False, map_location="cpu")
        arrs = []
        for sk in ("u", "v"):
            a = np.asarray(pt["arms"]["M0_OFF"][sk].numpy(), dtype=np.float64)
            for i in range(a.shape[0]):
                arrs.append(a[i])
        return arrs


def solve_3xl_for_coords(
    pred: Dict[str, Any],
    xyz_base: np.ndarray,
    anchors3: List[Tuple[int, int]],
    xl_bound: float,
    obs_I_noisy: torch.Tensor,
    use_saxs: bool,
) -> Tuple[np.ndarray, float]:
    """Triangulate RNA pose from 3 loose crosslinks (<= xl_bound) + Groove-Preserving Soft-Core SE(3) refinement!"""
    p_idx = np.where(pred["is_prot"])[0]
    r_idx = np.where(pred["is_rna"])[0]
    r_com = xyz_base[r_idx].mean(axis=0)
    r_xyz0_np = xyz_base[r_idx] - r_com
    r_xyz0_t = torch.tensor(r_xyz0_np, device=DEVICE, dtype=torch.float32)
    pt = e7.prepare_groove_physics_tensors(pred, xyz_base)
    r_g2l = {int(g): l for l, g in enumerate(r_idx)}

    # Exact Kabsch triangulation of the 3 anchor pairs (pure geometry from the 3 XL labels — ZERO native coords!)
    P_anc = np.stack([xyz_base[pg] for pg, _ in anchors3], axis=0)
    R_anc0 = np.stack([r_xyz0_np[r_g2l[rg]] for _, rg in anchors3], axis=0)
    R_tri, t_tri = e1.kabsch(R_anc0, P_anc)

    # Generate 64 multi-start perturbations around the Kabsch triangle (+-25 deg, +-4A) + mirror/flip guard!
    # Also include opposite-side flip across triangle plane so loose XLs can settle on the true non-clashing side!
    v1 = P_anc[1] - P_anc[0]; v2 = P_anc[2] - P_anc[0]
    n_pl = np.cross(v1, v2); n_pl /= (np.linalg.norm(n_pl) + 1e-12)
    p_cen = P_anc.mean(axis=0)

    rng = np.random.default_rng(12345)
    cR_list, ct_list = [R_tri], [t_tri]
    # Include 180-deg flip around each triangle edge (in case 3 XLs are nearly collinear!)
    for edge in (P_anc[1] - P_anc[0], P_anc[2] - P_anc[0], P_anc[2] - P_anc[1]):
        R_fl = e7.axis_angle_rot(edge, math.pi) @ R_tri
        t_fl = p_cen - R_fl @ R_anc0.mean(axis=0)
        cR_list.append(R_fl); ct_list.append(t_fl)
    # 60 local perturbations covering loose XL slack (+-28 deg, +-5A)
    for _ in range(60):
        base_i = rng.integers(0, 4)
        ax = rng.normal(size=3); ax /= (np.linalg.norm(ax) + 1e-12)
        ang = rng.uniform(-0.50, 0.50)
        dR = e7.axis_angle_rot(ax, ang)
        R_c = dR @ cR_list[base_i]
        shift = rng.normal(0.0, 2.5, size=3)
        t_c = (p_cen + shift) - R_c @ R_anc0.mean(axis=0)
        cR_list.append(R_c); ct_list.append(t_c)

    cR = torch.tensor(np.stack(cR_list), device=DEVICE, dtype=torch.float32)
    ct = torch.tensor(np.stack(ct_list), device=DEVICE, dtype=torch.float32)
    xl3_pairs = [(torch.tensor(xyz_base[pg], device=DEVICE, dtype=torch.float32), r_g2l[rg]) for pg, rg in anchors3]

    best_r_arr, best_e_arr = e7.screen_and_refine_manifold(
        r_xyz0_t, cR, ct, pt, top_k=24, steps=100,
        obs_I_noisy=obs_I_noisy if use_saxs else None,
        w_saxs=2500.0 if use_saxs else 0.0,
        xl_pairs=xl3_pairs, w_xl=30.0,
    )
    # Note: screen_and_refine_manifold uses default xl_bound=12.0 inside groove_physics_energy_batch;
    # let's pass explicit xl_bound via refine_se3_batch directly when xl_bound != 12.0!
    if abs(xl_bound - 12.0) > 1e-3:
        best_r_arr, best_e_arr = e7.refine_se3_batch(
            r_xyz0_t, cR[:24], ct[:24], pt, steps=100,
            obs_I_noisy=obs_I_noisy if use_saxs else None,
            w_saxs=2500.0 if use_saxs else 0.0,
            xl_pairs=xl3_pairs, w_xl=30.0, xl_bound=xl_bound,
        )
    bi = int(np.argmin(best_e_arr))
    return best_r_arr[bi], float(best_e_arr[bi])


def main() -> None:
    t_all = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    targets = [
        ("C6", "T06"),  # 9KBY
        ("C6", "T07"),  # 21CB
        ("C6", "T08"),  # 9M7U
        ("C6", "T04"),  # 9VVA
        ("C5", "T09"),  # 9XZQ
    ]

    print("=== EXP 9: 3-LOOSE-XL SE(3) PHASE TRANSITION (<=10/12/15A) + ALL-10 MONOMER ENSEMBLE + INDUCED-FIT RELAXATION (ZERO MSA!) ===")
    hdr = (
        f"{'COH':2s} {'TID':3s} {'PDB':4s} | {'Obs':5s} {'Ref2':5s} {'Rf2_10':6s} | "
        f"{'3XL15+NS':8s} | {'3XL12_Ph':8s} | {'3XL12+NS':8s} | {'3XL10+NS':8s} | "
        f"{'IF_Rel(12+NS,c15)':18s} | {'10Slot_3XL':10s} | {'s':4s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    rows = []
    for cohort, tid in targets:
        t0 = time.perf_counter()
        B = e5.load_target_bundle(cohort, tid)
        pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
        n2p, rmaps, ifaces = B["nat_to_pred"], B["res_maps"], B["exp_ifaces"]
        r_idx = np.where(pred["is_rna"])[0]

        anchors3 = extract_3_noncollinear_anchors(pred, nat, n2p, rmaps)

        # Realistic 3% noisy SAXS
        nat_p_ca = torch.tensor(nat["xyz"][nat["is_prot"] & (nat["atom_name"] == "CA")], device=DEVICE, dtype=torch.float32)
        nat_r_b = torch.tensor(nat["xyz"][nat["is_rna"] & np.isin(nat["atom_name"], ["P", "C1'"])], device=DEVICE, dtype=torch.float32)
        nat_logI = e5.debye_saxs_batch(nat_p_ca, nat_r_b.unsqueeze(0))[0]
        rng = np.random.default_rng(abs(hash(f"{cohort}_{tid}")) % (2**31))
        noise = torch.tensor(rng.normal(0.0, 0.03, size=len(e5.SAXS_Q)), device=DEVICE, dtype=torch.float32)
        obs_I_noisy = torch.clamp(1.12 * torch.pow(10.0, nat_logI) * (1.0 + noise) + 0.003, min=1e-5)

        def eval_r(r_arr: np.ndarray, base_xyz: np.ndarray) -> float:
            xc = base_xyz.copy(); xc[r_idx] = r_arr
            return float(e1.compute_pr_dockq_aligned(pred, xc, nat, n2p, rmaps, ifaces)["dockq"])

        # 1) Single-slot (Top-1 Protenix-v2 monomer) across 3 loose XL bounds!
        r_15ns, _ = solve_3xl_for_coords(pred, xyz_obs, anchors3, 15.0, obs_I_noisy, use_saxs=True)
        dq_15ns = eval_r(r_15ns, xyz_obs)

        r_12ph, _ = solve_3xl_for_coords(pred, xyz_obs, anchors3, 12.0, obs_I_noisy, use_saxs=False)
        dq_12ph = eval_r(r_12ph, xyz_obs)

        r_12ns, e_12ns = solve_3xl_for_coords(pred, xyz_obs, anchors3, 12.0, obs_I_noisy, use_saxs=True)
        dq_12ns = eval_r(r_12ns, xyz_obs)

        r_10ns, _ = solve_3xl_for_coords(pred, xyz_obs, anchors3, 10.0, obs_I_noisy, use_saxs=True)
        dq_10ns = eval_r(r_10ns, xyz_obs)

        # Stage-2 Induced-Fit Apo-Jaw Relaxation on 3XL(<=12A)+NS!
        xyz_12ns = xyz_obs.copy(); xyz_12ns[r_idx] = r_12ns
        xyz_12ns_rel, rel_d = e7.induced_fit_apo_jaw_relax_gpu(xyz_12ns, pred, steps=220)
        dq_12ns_rel = float(e1.compute_pr_dockq_aligned(pred, xyz_12ns_rel, nat, n2p, rmaps, ifaces)["dockq"])
        e7.write_minimal_mmcif(CIF_DIR / f"{cohort}_{tid}_{B['pdb']}_3xl12_ns_rigid.cif", pred, xyz_12ns, f"{B['pdb']}_3xl12r")
        e7.write_minimal_mmcif(CIF_DIR / f"{cohort}_{tid}_{B['pdb']}_3xl12_ns_ifrel.cif", pred, xyz_12ns_rel, f"{B['pdb']}_3xl12if")

        # 2) All-10 Protenix-v2 Monomer Conformer Ensemble (Ref2_10slot ceiling + blind energy-selected 10-slot 3XL12+NS!)
        all10 = load_all_10_slots(cohort, tid)
        nat_p_ch = sorted({str(nat["chain"][i]) for i in np.where(nat["is_prot"])[0] if str(nat["chain"][i]) in n2p})
        nat_r_ch = sorted({str(nat["chain"][i]) for i in np.where(nat["is_rna"])[0] if str(nat["chain"][i]) in n2p})
        ref2_10_best = 0.0
        ens_best_e = 1e18
        ens_best_xyz = None
        for s_xyz in all10:
            # Compute slot's Ref2 ceiling
            pred_s = {**pred, "xyz": s_xyz}
            Pp, Qp = e1.match_bb_aligned(pred_s, nat, n2p, rmaps, nat_p_ch)
            Pr, Qr = e1.match_bb_aligned(pred_s, nat, n2p, rmaps, nat_r_ch)
            Rp, tp = e1.kabsch(Pp, Qp); Rr, tr = e1.kabsch(Pr, Qr)
            xr2 = s_xyz.copy()
            xr2[pred["is_prot"]] = xr2[pred["is_prot"]] @ Rp.T + tp
            xr2[pred["is_rna"]] = xr2[pred["is_rna"]] @ Rr.T + tr
            ref2_10_best = max(ref2_10_best, float(e1.compute_pr_dockq_aligned(pred_s, xr2, nat, n2p, rmaps, ifaces)["dockq"]))

            # Blindly solve 3XL(<=12A)+NS on this slot conformer & keep lowest-energy conformer (ZERO native peeking!)
            rs_i, es_i = solve_3xl_for_coords(pred_s, s_xyz, anchors3, 12.0, obs_I_noisy, use_saxs=True)
            if es_i < ens_best_e:
                ens_best_e = es_i
                xc_s = s_xyz.copy(); xc_s[r_idx] = rs_i
                ens_best_xyz = xc_s

        dq_ens10 = float(e1.compute_pr_dockq_aligned(pred, ens_best_xyz, nat, n2p, rmaps, ifaces)["dockq"])
        ens_rel, ens_rel_d = e7.induced_fit_apo_jaw_relax_gpu(ens_best_xyz, pred, steps=220)
        dq_ens10_rel = float(e1.compute_pr_dockq_aligned(pred, ens_rel, nat, n2p, rmaps, ifaces)["dockq"])
        e7.write_minimal_mmcif(CIF_DIR / f"{cohort}_{tid}_{B['pdb']}_10slot_3xl12_ifrel.cif", pred, ens_rel, f"{B['pdb']}_10s3xl")

        dt = time.perf_counter() - t0
        if_s = f"{dq_12ns_rel:.3f} ({rel_d['c15_pre']:3d}->{rel_d['c15_post']:2d})"
        print(
            f"{cohort:2s} {tid:3s} {B['pdb']:4s} | {B['obs_dq']:.3f} {B['ref2_dq']:.3f}  {ref2_10_best:.3f} | "
            f"  {dq_15ns:.3f}  |   {dq_12ph:.3f}  |   {dq_12ns:.3f}  |   {dq_10ns:.3f}  | "
            f"{if_s:18s} | {dq_ens10:.3f}/{dq_ens10_rel:.3f} | {dt:4.1f}",
            flush=True,
        )
        rows.append({
            "cohort": cohort, "tid": tid, "pdb": B["pdb"],
            "obs_dq": B["obs_dq"], "ref2_dq": B["ref2_dq"], "ref2_10slot_ceiling": ref2_10_best,
            "xl3_15_ns": dq_15ns, "xl3_12_phys": dq_12ph, "xl3_12_ns": dq_12ns, "xl3_10_ns": dq_10ns,
            "xl3_12_ns_ifrel": dq_12ns_rel, "rel": rel_d,
            "ens10_3xl12_ns": dq_ens10, "ens10_3xl12_ifrel": dq_ens10_rel, "ens10_rel": ens_rel_d,
            "wall_s": round(dt, 2),
        })

    print("-" * len(hdr), flush=True)
    m_obs = float(np.mean([r["obs_dq"] for r in rows]))
    m_ref = float(np.mean([r["ref2_dq"] for r in rows]))
    m_ref10 = float(np.mean([r["ref2_10slot_ceiling"] for r in rows]))
    print(f"EXP 9 SUMMARY (5 FAILED POST-CUTOFF RNPs | Wall = {time.perf_counter()-t_all:.1f}s):")
    print(f"  Raw Protenix-v2 Baseline (0 MSA)   : Mean={m_obs:.4f} | Pass>=0.23: 0/5")
    print(f"  Rigid Ref2 Ceiling (Slot-0 / 10-Sl): Slot0={m_ref:.4f} (5/5) | Best-10-Slot={m_ref10:.4f} (5/5)")
    for lbl, key in [
        ("3 Loose XL (<=15A) + 3% Noisy SAXS ", "xl3_15_ns"),
        ("3 Loose XL (<=12A) Phys ONLY       ", "xl3_12_phys"),
        ("3 Loose XL (<=12A) + 3% Noisy SAXS ", "xl3_12_ns"),
        ("3 Loose XL (<=12A)+NS + IF-Relaxed ", "xl3_12_ns_ifrel"),
        ("3 Loose XL (<=10A) + 3% Noisy SAXS ", "xl3_10_ns"),
        ("All-10 Monomer Ensemble 3XL12+NS   ", "ens10_3xl12_ns"),
        ("All-10 Monomer Ensemble + IF-Relax ", "ens10_3xl12_ifrel"),
    ]:
        vs = [r[key] for r in rows]
        mv = float(np.mean(vs)); pv = sum(v >= 0.23 for v in vs)
        pct = 100.0 * (mv - m_obs) / max(1e-6, m_ref - m_obs)
        print(f"  {lbl}: Mean={mv:.4f} (delta={mv-m_obs:+.4f}, {pct:5.1f}% ceiling) | Pass>=0.23: {pv}/5")

    out_path = OUT_DIR / "exp9_3xl_and_10slot_results.json"
    out_path.write_text(json.dumps({"rows": rows, "wall_s": round(time.perf_counter() - t_all, 2)}, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
