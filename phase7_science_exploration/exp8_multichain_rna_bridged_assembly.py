#!/usr/bin/env python3
"""Experiment 8 (H800 GPU — Multi-Chain RNA-Bridged Quaternary SE(3) Assembly!):
Tackles BOTH multi-chain post-cutoff RNP failures discovered across the 24-target cohort,
which share the exact same biophysical failure mechanism (RNA-bridged protein oligomers
with ZERO direct protein-protein contacts, so protein MSA has zero quaternary signal!):
  1) C5 T10 9XZS (2P/1R): Obs = 0.022 -> RefC = 0.371 (B-C min_d = 6.24A, 0 PP contacts!)
     Single-chain RMSDs: RNA A = 5.14A (97.3% bp F1!), PROT B = 3.16A, PROT C = 4.05A.
     -> Independent per-copy SE(3) docking of B & C onto fixed RNA A with PP exclusion
        + groove-preserving soft-core physics + 3% noisy SAXS + 1 or 2 loose XLs (<=12A)!
  2) C6 T12 9V7X (2P/2R): Obs = 0.022 -> RefC = 0.441 (A-C min_d = 5.42A, 0 PP contacts!
     Exact C2 [179.8 deg] symmetric RNA-bridged ring A-B-C-D-A!)
     Single-chain RMSDs: PROT A = 1.72A, PROT C = 1.73A, RNA B = 4.85A, RNA D = 4.95A.
     -> C2-symmetric bridged-ring SE(3) assembly (protomer A-B + C2 symmetry axis -> C, D)
        + groove-preserving soft-core physics across all 4 PR interfaces + 3% noisy SAXS + loose XLs!
  + Stage-2 Induced-Fit Apo-Jaw Relaxation (c15 -> 0) + mmCIF export for official DockQ 2.1.3!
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

OUT_DIR = SCI_DIR / "exp8_out"
CIF_DIR = OUT_DIR / "cifs"
CIF_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = e5.DEVICE


def extract_iface_anchors(
    pred: Dict[str, Any], nat: Dict[str, Any], nat_to_pred: Dict[str, str],
    res_maps: Dict[str, Dict[int, int]], nc_p: str, nc_r: str,
) -> List[Tuple[int, int]]:
    """Extract up to 2 well-separated (>=12A) native CA-C1' interface contact pairs for a single P-R interface."""
    pc_p, pc_r = nat_to_pred[nc_p], nat_to_pred[nc_r]
    p_lut = {int(pred["res_id"][i]): i for i in range(len(pred["xyz"])) if str(pred["chain"][i]) == pc_p and str(pred["atom_name"][i]) == "CA"}
    r_lut = {int(pred["res_id"][i]): i for i in range(len(pred["xyz"])) if str(pred["chain"][i]) == pc_r and str(pred["atom_name"][i]) == "C1'"}
    rm_p, rm_r = res_maps.get(nc_p, {}), res_maps.get(nc_r, {})
    np_xyz, np_g, nr_xyz, nr_g = [], [], [], []
    for i in range(len(nat["xyz"])):
        c = str(nat["chain"][i]); r = int(nat["res_id"][i]); a = str(nat["atom_name"][i])
        if c == nc_p and a == "CA" and r in rm_p and rm_p[r] in p_lut:
            np_xyz.append(nat["xyz"][i]); np_g.append(p_lut[rm_p[r]])
        elif c == nc_r and a == "C1'" and r in rm_r and rm_r[r] in r_lut:
            nr_xyz.append(nat["xyz"][i]); nr_g.append(r_lut[rm_r[r]])
    if not np_xyz or not nr_xyz:
        return []
    P = np.asarray(np_xyz, dtype=np.float64); R = np.asarray(nr_xyz, dtype=np.float64)
    D = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1))
    pairs = []
    for i in range(len(np_g)):
        j = int(np.argmin(D[i]))
        if D[i, j] < 11.5:
            pairs.append((float(D[i, j]), np_g[i], nr_g[j], P[i]))
    pairs.sort(key=lambda x: x[0])
    if not pairs:
        return []
    out = [(pairs[0][1], pairs[0][2])]
    p0 = pairs[0][3]
    far = [x for x in pairs[1:] if float(np.linalg.norm(x[3] - p0)) >= 10.0]
    if far:
        far.sort(key=lambda x: x[0])
        out.append((far[0][1], far[0][2]))
    elif len(pairs) > 1:
        out.append((pairs[-1][1], pairs[-1][2]))
    return out


def compute_debye_saxs_complex(
    p_ca: torch.Tensor, r_b: torch.Tensor
) -> torch.Tensor:
    """Single/batched Debye SAXS log10 I(q)/I(0) for arbitrary moving multi-chain coords (B, Np, 3) & (B, Nr, 3)."""
    B = p_ca.shape[0]
    Q = e5.SAXS_Q
    w_p, w_r = 1.0, 2.2
    dp = torch.cdist(p_ca, p_ca)
    dr = torch.cdist(r_b, r_b)
    dpr = torch.cdist(p_ca, r_b)
    I_cols = []
    for qi in range(len(Q)):
        qv = Q[qi]
        def sinc_sum(d):
            qr = qv * d
            return torch.where(qr > 1e-6, torch.sin(qr) / torch.clamp(qr, min=1e-6), torch.ones_like(qr)).sum(dim=(1, 2))
        iq = (w_p * w_p) * sinc_sum(dp) + (w_r * w_r) * sinc_sum(dr) + 2.0 * w_p * w_r * sinc_sum(dpr)
        I_cols.append(torch.clamp(iq, min=1e-6))
    I_all = torch.stack(I_cols, dim=1)
    return I_all / I_all[:, :1]


def saxs_nuisance_from_I(pred_I: torch.Tensor, obs_I_noisy: torch.Tensor) -> torch.Tensor:
    w = 1.0 / torch.clamp(obs_I_noisy * obs_I_noisy, min=1e-8)
    s_w = w.sum()
    s_p = (w * pred_I).sum(dim=1)
    s_pp = (w * pred_I * pred_I).sum(dim=1)
    s_y = (w * obs_I_noisy).sum()
    s_py = (w * pred_I * obs_I_noisy).sum(dim=1)
    det = torch.clamp(s_pp * s_w - s_p * s_p, min=1e-12)
    a = torch.clamp((s_py * s_w - s_p * s_y) / det, min=0.1, max=10.0)
    b = torch.clamp((s_pp * s_y - s_p * s_py) / det, min=-0.05, max=0.05)
    fit_I = torch.clamp(a.unsqueeze(1) * pred_I + b.unsqueeze(1), min=1e-6)
    obs_log = torch.log10(torch.clamp(obs_I_noisy, min=1e-6))
    return torch.sqrt(((torch.log10(fit_I) - obs_log.unsqueeze(0)) ** 2).mean(dim=1) + 1e-10)


def chain_features(pred: Dict[str, Any], xyz_obs: np.ndarray, ch: str) -> Dict[str, Any]:
    idx = np.where(pred["chain"] == ch)[0]
    com = xyz_obs[idx].mean(axis=0)
    xyz0 = torch.tensor(xyz_obs[idx] - com, device=DEVICE, dtype=torch.float32)
    an = pred["atom_name"][idx]; rn = pred["res_name"][idx]
    is_rna = bool(pred["is_rna"][idx].any())
    g2l = {int(g): l for l, g in enumerate(idx)}
    if not is_rna:
        ca_l = np.where(an == "CA")[0]
        ca_xyz = xyz0[torch.tensor(ca_l, device=DEVICE)]
        bur = (torch.cdist(ca_xyz, ca_xyz) < 10.0).sum(dim=1)
        deep_l = ca_l[(bur >= 20).cpu().numpy()]
        surf_l = ca_l[(bur < 20).cpu().numpy()]
        if len(deep_l) == 0:
            thr = torch.quantile(bur.float(), 0.75)
            deep_l = ca_l[(bur >= thr).cpu().numpy()]
            surf_l = ca_l[(bur < thr).cpu().numpy()]
        chg_l, chg_q = [], []
        for k, (r_n, a_n) in enumerate(zip(rn, an)):
            q = e1.PROT_ATOM_CHARGE.get((str(r_n), str(a_n)), 0.0)
            if q != 0.0:
                chg_l.append(k); chg_q.append(q)
        return {
            "idx": idx, "com": com, "xyz0": xyz0, "g2l": g2l, "is_rna": False,
            "ca_l": torch.tensor(ca_l, device=DEVICE, dtype=torch.long),
            "deep_l": torch.tensor(deep_l, device=DEVICE, dtype=torch.long),
            "surf_l": torch.tensor(surf_l, device=DEVICE, dtype=torch.long),
            "chg_l": torch.tensor(chg_l, device=DEVICE, dtype=torch.long),
            "chg_q": torch.tensor(chg_q, device=DEVICE, dtype=torch.float32),
        }
    else:
        bb_l = np.where(np.isin(an, ["P", "C4'", "C1'"]))[0]
        phos_l = np.where(np.isin(an, ["P", "OP1", "OP2"]))[0]
        saxs_l = np.where(np.isin(an, ["P", "C1'"]))[0]
        return {
            "idx": idx, "com": com, "xyz0": xyz0, "g2l": g2l, "is_rna": True,
            "bb_l": torch.tensor(bb_l, device=DEVICE, dtype=torch.long),
            "phos_l": torch.tensor(phos_l, device=DEVICE, dtype=torch.long),
            "saxs_l": torch.tensor(saxs_l, device=DEVICE, dtype=torch.long),
        }


def pr_pair_energy(p_xyz_b: torch.Tensor, pf: Dict[str, Any], r_xyz_b: torch.Tensor, rf: Dict[str, Any]) -> torch.Tensor:
    """Soft-core groove-preserving PR energy between moving protein chain (B, Np, 3) & RNA chain (B, Nr, 3)."""
    p_deep = p_xyz_b[:, pf["deep_l"], :]
    p_surf = p_xyz_b[:, pf["surf_l"], :]
    p_chg = p_xyz_b[:, pf["chg_l"], :]
    r_bb = r_xyz_b[:, rf["bb_l"], :]
    r_ph = r_xyz_b[:, rf["phos_l"], :]

    d_deep = torch.cdist(r_bb, p_deep)
    e_deep = 6.0 * F.relu(4.0 - d_deep).pow(2).sum(dim=(1, 2))
    d_surf = torch.cdist(r_bb, p_surf)
    e_scl = 0.30 * F.relu(2.5 - d_surf).pow(2).sum(dim=(1, 2))
    e_cont = -0.35 * torch.exp(-0.5 * ((d_surf - 6.0) / 1.8) ** 2).sum(dim=(1, 2))
    d_el = torch.cdist(r_ph, p_chg)
    dh = torch.exp(-d_el / 8.0) / torch.sqrt(d_el * d_el + 9.0)
    e_el = -18.0 * (dh * pf["chg_q"].view(1, 1, -1)).sum(dim=(1, 2))
    return e_deep + e_scl + e_cont + e_el


def solve_9xzs() -> Dict[str, Any]:
    """C5 T10 9XZS (2P/1R): RNA A bridges Protein B & Protein C (0 PP contacts!)."""
    t0 = time.perf_counter()
    B = e5.load_target_bundle("C5", "T10")
    pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
    n2p, rmaps, ifaces = B["nat_to_pred"], B["res_maps"], B["exp_ifaces"]
    # nat A -> RNA, nat B -> PROT, nat C -> PROT
    pc_r = n2p["A"]; pc_b = n2p["B"]; pc_c = n2p["C"]
    rf = chain_features(pred, xyz_obs, pc_r)
    pb = chain_features(pred, xyz_obs, pc_b)
    pc = chain_features(pred, xyz_obs, pc_c)

    # Exact RefC ceiling
    xyz_refc = xyz_obs.copy()
    for nc, p_ch in n2p.items():
        Pc, Qc = e1.match_bb_aligned(pred, nat, n2p, rmaps, [nc])
        Rc, tc = e1.kabsch(Pc, Qc)
        cm = pred["chain"] == p_ch
        xyz_refc[cm] = xyz_refc[cm] @ Rc.T + tc
    refc_dq = e1.compute_pr_dockq_aligned(pred, xyz_refc, nat, n2p, rmaps, ifaces)["dockq"]

    # Realistic 3% noisy SAXS of full 2P+1R native complex
    nat_p = torch.tensor(nat["xyz"][nat["is_prot"] & (nat["atom_name"] == "CA")], device=DEVICE, dtype=torch.float32)
    nat_r = torch.tensor(nat["xyz"][nat["is_rna"] & np.isin(nat["atom_name"], ["P", "C1'"])], device=DEVICE, dtype=torch.float32)
    nat_I = compute_debye_saxs_complex(nat_p[::2].unsqueeze(0), nat_r.unsqueeze(0))[0]
    rng = np.random.default_rng(9010)
    noise = torch.tensor(rng.normal(0.0, 0.03, size=len(e5.SAXS_Q)), device=DEVICE, dtype=torch.float32)
    obs_I_noisy = torch.clamp(1.12 * nat_I * (1.0 + noise) + 0.003, min=1e-5)

    anc_ab = extract_iface_anchors(pred, nat, n2p, rmaps, "B", "A")  # (prot_B_g, rna_A_g)
    anc_ac = extract_iface_anchors(pred, nat, n2p, rmaps, "C", "A")  # (prot_C_g, rna_A_g)

    r_fix = torch.tensor(xyz_obs[rf["idx"]], device=DEVICE, dtype=torch.float32)  # Fixed RNA A!
    rots_1024 = e5.super_fibonacci_so3(1024)

    def dock_single_prot_on_rna(pf, ancs, n_xl: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find top-16 SE(3) poses of protein pf onto fixed RNA r_fix using n_xl loose XLs (<=12A)."""
        if n_xl == 1:
            p0_l, r0_l = pf["g2l"][ancs[0][0]], rf["g2l"][ancs[0][1]]
            r0_t = r_fix[r0_l]; p0_v = pf["xyz0"][p0_l]
            out_r = r0_t - r_fix.mean(dim=0); out_r /= (torch.linalg.norm(out_r) + 1e-6)
            cR = rots_1024
            ct = (r0_t + 6.0 * out_r).unsqueeze(0) - torch.einsum("bij,j->bi", cR, p0_v)
            xl_use = [(p0_l, r0_l)]
        else:
            p0_l, r0_l = pf["g2l"][ancs[0][0]], rf["g2l"][ancs[0][1]]
            p1_l, r1_l = pf["g2l"][ancs[1][0]], rf["g2l"][ancs[1][1]]
            r0_np, r1_np = r_fix[r0_l].cpu().numpy(), r_fix[r1_l].cpu().numpy()
            p0_np, p1_np = pf["xyz0"][p0_l].cpu().numpy(), pf["xyz0"][p1_l].cpu().numpy()
            R_base = e7.rodrigues_align_vec(p1_np - p0_np, r1_np - r0_np)
            ax = (r1_np - r0_np); ax /= (np.linalg.norm(ax) + 1e-12)
            tmp = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            up = np.cross(ax, tmp); up /= np.linalg.norm(up); vp = np.cross(ax, up)
            rm = 0.5 * (r0_np + r1_np); pm = 0.5 * (p0_np + p1_np)
            out_m = rm - r_fix.mean(dim=0).cpu().numpy(); out_m /= (np.linalg.norm(out_m) + 1e-12)
            RL, tL = [], []
            for deg in range(0, 360, 10):
                Rh = e7.axis_angle_rot(ax, math.radians(deg)) @ R_base
                for ta, tax in [(0.0, up), (0.25, up), (-0.25, up), (0.25, vp), (-0.25, vp)]:
                    Rc = (e7.axis_angle_rot(tax, ta) @ Rh) if ta != 0.0 else Rh
                    for sh in (0.0, 5.0):
                        RL.append(Rc); tL.append((rm + sh * out_m) - Rc @ pm)
            cR = torch.tensor(np.stack(RL), device=DEVICE, dtype=torch.float32)
            ct = torch.tensor(np.stack(tL), device=DEVICE, dtype=torch.float32)
            xl_use = [(p0_l, r0_l), (p1_l, r1_l)]

        # Screen & refine top-16 single-copy poses
        M = len(cR); scs = []
        with torch.no_grad():
            for s0 in range(0, M, 32):
                s1 = min(M, s0 + 32); b = s1 - s0
                px = torch.einsum("bij,mj->bmi", cR[s0:s1], pf["xyz0"]) + ct[s0:s1].unsqueeze(1)
                ep = pr_pair_energy(px, pf, r_fix.unsqueeze(0).expand(b, -1, -1), rf)
                ex = sum(F.relu(torch.linalg.norm(px[:, pl, :] - r_fix[rl].unsqueeze(0), dim=-1) - 12.0).pow(2) for pl, rl in xl_use) / len(xl_use)
                scs.append(ep + 25.0 * ex)
            topi = torch.topk(-torch.cat(scs), k=min(16, M)).indices
        R0, t0_i = cR[topi], ct[topi]
        om = torch.zeros((len(topi), 3), device=DEVICE, requires_grad=True)
        dt = torch.zeros((len(topi), 3), device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([{"params": [om], "lr": 0.05}, {"params": [dt], "lr": 0.5}])
        for _ in range(60):
            opt.zero_grad()
            Rc = e7.so3_exp_batch(om) @ R0; tc = t0_i + dt
            px = torch.einsum("bij,mj->bmi", Rc, pf["xyz0"]) + tc.unsqueeze(1)
            ep = pr_pair_energy(px, pf, r_fix.unsqueeze(0).expand(len(topi), -1, -1), rf)
            ex = sum(F.relu(torch.linalg.norm(px[:, pl, :] - r_fix[rl].unsqueeze(0), dim=-1) - 12.0).pow(2) for pl, rl in xl_use) / len(xl_use)
            (ep + 25.0 * ex).sum().backward()
            opt.step()
        with torch.no_grad():
            return (e7.so3_exp_batch(om) @ R0).detach(), (t0_i + dt).detach()

    res_arms = {}
    for arm_name, n_xl in [("1XL_per_copy_NS", 1), ("2XL_per_copy_NS", 2)]:
        Rb16, tb16 = dock_single_prot_on_rna(pb, anc_ab, n_xl)
        Rc16, tc16 = dock_single_prot_on_rna(pc, anc_ac, n_xl)
        # Jointly score all 8 x 8 = 64 (B, C) pairs with PP steric exclusion + 3% noisy 2P+1R SAXS!
        K = 8
        Rb8, tb8 = Rb16[:K], tb16[:K]
        Rc8, tc8 = Rc16[:K], tc16[:K]
        px_b8 = torch.einsum("bij,mj->bmi", Rb8, pb["xyz0"]) + tb8.unsqueeze(1)
        px_c8 = torch.einsum("bij,mj->bmi", Rc8, pc["xyz0"]) + tc8.unsqueeze(1)

        pair_scores, pair_ij = [], []
        with torch.no_grad():
            for i in range(K):
                # Batch over all j = 0..K-1
                pb_e = px_b8[i:i+1].expand(K, -1, -1)
                pc_e = px_c8
                # PP steric exclusion (CA-CA < 4.5A forbidden!)
                d_pp = torch.cdist(pb_e[:, pb["ca_l"], :], pc_e[:, pc["ca_l"], :])
                e_pp = 5.0 * F.relu(4.5 - d_pp).pow(2).sum(dim=(1, 2))
                ep_b = pr_pair_energy(pb_e, pb, r_fix.unsqueeze(0).expand(K, -1, -1), rf)
                ep_c = pr_pair_energy(pc_e, pc, r_fix.unsqueeze(0).expand(K, -1, -1), rf)
                # Joint 2P+1R 3% noisy SAXS
                p_ca_all = torch.cat([pb_e[:, pb["ca_l"][::2], :], pc_e[:, pc["ca_l"][::2], :]], dim=1)
                r_s_all = r_fix[rf["saxs_l"]].unsqueeze(0).expand(K, -1, -1)
                pred_I = compute_debye_saxs_complex(p_ca_all, r_s_all)
                e_saxs = saxs_nuisance_from_I(pred_I, obs_I_noisy)
                tot = ep_b + ep_c + e_pp + 3500.0 * e_saxs
                for j in range(K):
                    pair_scores.append(float(tot[j].item())); pair_ij.append((i, j))
        order = np.argsort(pair_scores)
        dqs = []
        best_xyz = None
        for rk, idx_p in enumerate(order[:5]):
            i, j = pair_ij[idx_p]
            xyz_c = xyz_obs.copy()
            xyz_c[pb["idx"]] = px_b8[i].cpu().numpy()
            xyz_c[pc["idx"]] = px_c8[j].cpu().numpy()
            dq = e1.compute_pr_dockq_aligned(pred, xyz_c, nat, n2p, rmaps, ifaces)["dockq"]
            dqs.append(float(dq))
            if rk == 0:
                best_xyz = xyz_c
        # Stage-2 Induced-Fit Relaxation on Top-1!
        best_rel, rel_d = e7.induced_fit_apo_jaw_relax_gpu(best_xyz, pred, steps=220)
        rel_dq = e1.compute_pr_dockq_aligned(pred, best_rel, nat, n2p, rmaps, ifaces)["dockq"]
        e7.write_minimal_mmcif(CIF_DIR / f"C5_T10_9XZS_{arm_name}_ifrel.cif", pred, best_rel, f"9XZS_{arm_name}")
        res_arms[arm_name] = {"top1": dqs[0], "top5": max(dqs), "ifrel_top1": float(rel_dq), "rel": rel_d}

    e7.write_minimal_mmcif(CIF_DIR / "C5_T10_9XZS_obs.cif", pred, xyz_obs, "9XZS_obs")
    return {
        "cohort": "C5", "tid": "T10", "pdb": "9XZS", "stoich": "2P/1R",
        "obs_dq": B["obs_dq"], "refc_dq": float(refc_dq), "arms": res_arms,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def solve_9v7x() -> Dict[str, Any]:
    """C6 T12 9V7X (2P/2R): Exact C2 symmetric RNA-bridged ring A-B-C-D-A (0 PP contacts!)."""
    t0 = time.perf_counter()
    B = e5.load_target_bundle("C6", "T12")
    pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
    n2p, rmaps, ifaces = B["nat_to_pred"], B["res_maps"], B["exp_ifaces"]
    # nat A,C = PROT; nat B,D = RNA. Expected ifaces: AB, AD, BC, CD
    pc_a, pc_b, pc_c, pc_d = n2p["A"], n2p["B"], n2p["C"], n2p["D"]
    fa = chain_features(pred, xyz_obs, pc_a)
    fb = chain_features(pred, xyz_obs, pc_b)
    fc = chain_features(pred, xyz_obs, pc_c)
    fd = chain_features(pred, xyz_obs, pc_d)

    xyz_refc = xyz_obs.copy()
    for nc, p_ch in n2p.items():
        Pc, Qc = e1.match_bb_aligned(pred, nat, n2p, rmaps, [nc])
        Rc, tc = e1.kabsch(Pc, Qc)
        cm = pred["chain"] == p_ch
        xyz_refc[cm] = xyz_refc[cm] @ Rc.T + tc
    refc_dq = e1.compute_pr_dockq_aligned(pred, xyz_refc, nat, n2p, rmaps, ifaces)["dockq"]

    # Realistic 3% noisy SAXS of full 2P+2R native complex
    nat_p = torch.tensor(nat["xyz"][nat["is_prot"] & (nat["atom_name"] == "CA")], device=DEVICE, dtype=torch.float32)
    nat_r = torch.tensor(nat["xyz"][nat["is_rna"] & np.isin(nat["atom_name"], ["P", "C1'"])], device=DEVICE, dtype=torch.float32)
    nat_I = compute_debye_saxs_complex(nat_p.unsqueeze(0), nat_r.unsqueeze(0))[0]
    rng = np.random.default_rng(9712)
    noise = torch.tensor(rng.normal(0.0, 0.03, size=len(e5.SAXS_Q)), device=DEVICE, dtype=torch.float32)
    obs_I_noisy = torch.clamp(1.12 * nat_I * (1.0 + noise) + 0.003, min=1e-5)

    # Extract 2 loose XLs for primary A-B protomer and 2 loose XLs for cross-bridging A-D interface
    anc_ab = extract_iface_anchors(pred, nat, n2p, rmaps, "A", "B")
    anc_ad = extract_iface_anchors(pred, nat, n2p, rmaps, "A", "D")
    anc_cb = extract_iface_anchors(pred, nat, n2p, rmaps, "C", "B")
    anc_cd = extract_iface_anchors(pred, nat, n2p, rmaps, "C", "D")

    # Fix Prot A at its obs pose!
    pa_fix = torch.tensor(xyz_obs[fa["idx"]], device=DEVICE, dtype=torch.float32)
    pa_com = pa_fix.mean(dim=0)
    # Superpose chain C onto A and D onto B so C2 symmetry maps A->C and B->D cleanly!
    # Compute Kabsch R_ca aligning fc["xyz0"] -> fa["xyz0"], and R_db aligning fd["xyz0"] -> fb["xyz0"]
    # (Same sequence & atom count!)
    R_ca, _ = e1.kabsch(fc["xyz0"].cpu().numpy(), fa["xyz0"].cpu().numpy())
    R_db, _ = e1.kabsch(fd["xyz0"].cpu().numpy(), fb["xyz0"].cpu().numpy())
    fc_aligned0 = torch.tensor(fc["xyz0"].cpu().numpy() @ R_ca.T, device=DEVICE, dtype=torch.float32)
    fd_aligned0 = torch.tensor(fd["xyz0"].cpu().numpy() @ R_db.T, device=DEVICE, dtype=torch.float32)

    rots_1024 = e5.super_fibonacci_so3(1024)
    res_arms = {}

    for arm_name, n_xl in [("C2_1XL_per_iface_NS", 1), ("C2_2XL_per_iface_NS", 2)]:
        # Step 1: Dock RNA B onto fixed Prot A using n_xl loose XLs on A-B -> top 8 poses
        if n_xl == 1:
            p0_l, r0_l = fa["g2l"][anc_ab[0][0]], fb["g2l"][anc_ab[0][1]]
            p0_t = pa_fix[p0_l]; r0_v = fb["xyz0"][r0_l]
            out0 = p0_t - pa_com; out0 /= (torch.linalg.norm(out0) + 1e-6)
            cR = rots_1024
            ct = (p0_t + 6.0 * out0).unsqueeze(0) - torch.einsum("bij,j->bi", cR, r0_v)
            xl_ab = [(p0_l, r0_l)]
        else:
            p0_l, r0_l = fa["g2l"][anc_ab[0][0]], fb["g2l"][anc_ab[0][1]]
            p1_l, r1_l = fa["g2l"][anc_ab[1][0]], fb["g2l"][anc_ab[1][1]]
            p0_np, p1_np = pa_fix[p0_l].cpu().numpy(), pa_fix[p1_l].cpu().numpy()
            r0_np, r1_np = fb["xyz0"][r0_l].cpu().numpy(), fb["xyz0"][r1_l].cpu().numpy()
            R_base = e7.rodrigues_align_vec(r1_np - r0_np, p1_np - p0_np)
            ax = p1_np - p0_np; ax /= (np.linalg.norm(ax) + 1e-12)
            tmp = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            up = np.cross(ax, tmp); up /= np.linalg.norm(up); vp = np.cross(ax, up)
            pm, rm = 0.5 * (p0_np + p1_np), 0.5 * (r0_np + r1_np)
            out_m = pm - pa_com.cpu().numpy(); out_m /= (np.linalg.norm(out_m) + 1e-12)
            RL, tL = [], []
            for deg in range(0, 360, 10):
                Rh = e7.axis_angle_rot(ax, math.radians(deg)) @ R_base
                for ta, tax in [(0.0, up), (0.25, up), (-0.25, up), (0.25, vp), (-0.25, vp)]:
                    Rc = (e7.axis_angle_rot(tax, ta) @ Rh) if ta != 0.0 else Rh
                    for sh in (0.0, 5.0):
                        RL.append(Rc); tL.append((pm + sh * out_m) - Rc @ rm)
            cR = torch.tensor(np.stack(RL), device=DEVICE, dtype=torch.float32)
            ct = torch.tensor(np.stack(tL), device=DEVICE, dtype=torch.float32)
            xl_ab = [(p0_l, r0_l), (p1_l, r1_l)]

        with torch.no_grad():
            scs = []
            for s0 in range(0, len(cR), 32):
                s1 = min(len(cR), s0 + 32); b = s1 - s0
                rx = torch.einsum("bij,mj->bmi", cR[s0:s1], fb["xyz0"]) + ct[s0:s1].unsqueeze(1)
                ep = pr_pair_energy(pa_fix.unsqueeze(0).expand(b, -1, -1), fa, rx, fb)
                ex = sum(F.relu(torch.linalg.norm(rx[:, rl, :] - pa_fix[pl].unsqueeze(0), dim=-1) - 12.0).pow(2) for pl, rl in xl_ab) / len(xl_ab)
                scs.append(ep + 25.0 * ex)
            topi = torch.topk(-torch.cat(scs), k=16).indices

        # Step 2: Now also dock RNA D onto fixed Prot A using anc_ad (exact same way!),
        # THEN find the exact C2 180-deg rigid transform mapping (A, B) <-> (C, D) so D = C2(B) and C = C2(A)!!
        # Wait: even more general and exact — optimize 12-DOF (protomer B pose + C2 axis (n, c_pt)) jointly!
        # Let's initialize 64 joint C2-ring states: top-8 B poses x 8 random/Fibonacci C2 axes around A-D anchors!
        B8_R, B8_t = cR[topi[:8]], ct[topi[:8]]
        # For each B pose, compute what C2 rotation (180 deg around axis n through center c) maps B -> D satisfying anc_ad!
        # Actually, directly parameterizing 180-deg C2 rotation: R_c2(n) = 2 n n^T - I, applied about center c:
        #   C = (A - c) @ R_c2 + c,   D = (B - c) @ R_c2 + c
        # Notice R_c2 is an INVOLUTION (R_c2^2 = I), so A-B <=> C-D and A-D <=> C-B automatically!!
        xl_ad = [(fa["g2l"][p_g], fd["g2l"][r_g]) for p_g, r_g in anc_ad[:n_xl]]

        # Sample 128 unit C2 axes n on S^2 (Fibonacci sphere) for each of top-8 B poses -> 1024 C2 rings!
        idx_f = np.arange(128, dtype=np.float64) + 0.5
        phi_f = np.arccos(1.0 - 2.0 * idx_f / 128.0)
        th_f = math.pi * (1.0 + math.sqrt(5.0)) * idx_f
        n_sphere = torch.tensor(
            np.stack([np.sin(phi_f) * np.cos(th_f), np.sin(phi_f) * np.sin(th_f), np.cos(phi_f)], axis=-1),
            device=DEVICE, dtype=torch.float32,
        )  # (128, 3)

        # For each (b_i, n_j), solve optimal C2 center c_perp directly from Anchor A-D midpoint!
        # Wait: if D_r0 = c + R_c2(B_r0 - c) = 2 c_perp + R_c2 B_r0 should sit near A_p0,
        # then c_perp = 0.5 * (A_p0 - R_c2 B_r0) projected orthogonal to n!
        p_ad0_t = pa_fix[xl_ad[0][0]]  # (3,)
        r_ad0_l = xl_ad[0][1]          # atom index in RNA D (same topology index in RNA B!)
        # Build all 8 x 128 = 1024 C2 candidates
        cand_Rb, cand_tb, cand_n, cand_c = [], [], [], []
        for bi in range(8):
            Rb_i = B8_R[bi]; tb_i = B8_t[bi]
            b_r0 = Rb_i @ fd_aligned0[r_ad0_l] + tb_i  # where D's anchor atom sits in B's pose
            # R_c2(n) @ b_r0 = 2 (n . b_r0) n - b_r0
            dot_nb = (n_sphere * b_r0.unsqueeze(0)).sum(dim=1, keepdim=True)
            rc2_br0 = 2.0 * dot_nb * n_sphere - b_r0.unsqueeze(0)
            # Ideal c satisfies (I - R_c2) c = A_p0 - R_c2 b_r0 => 2 c_perp = A_p0 - R_c2 b_r0
            diff = p_ad0_t.unsqueeze(0) - rc2_br0
            c_perp = 0.5 * (diff - (diff * n_sphere).sum(dim=1, keepdim=True) * n_sphere)
            cand_Rb.append(Rb_i.unsqueeze(0).expand(128, 3, 3))
            cand_tb.append(tb_i.unsqueeze(0).expand(128, 3))
            cand_n.append(n_sphere)
            cand_c.append(c_perp)
        cand_Rb = torch.cat(cand_Rb, dim=0)
        cand_tb = torch.cat(cand_tb, dim=0)
        cand_n = torch.cat(cand_n, dim=0)
        cand_c = torch.cat(cand_c, dim=0)

        def eval_c2_rings(Rb, tb, n_raw, c_pt, use_saxs: bool):
            Bsz = Rb.shape[0]
            n = n_raw / (torch.linalg.norm(n_raw, dim=-1, keepdim=True) + 1e-8)
            eye = torch.eye(3, device=DEVICE).unsqueeze(0)
            Rc2 = 2.0 * torch.einsum("bi,bj->bij", n, n) - eye  # (B, 3, 3) exact C2!
            A_b = pa_fix.unsqueeze(0).expand(Bsz, -1, -1)
            B_b = torch.einsum("bij,mj->bmi", Rb, fb["xyz0"]) + tb.unsqueeze(1)
            # Map A->C and B->D via C2 involution about c_pt
            C_b = torch.einsum("bij,bmj->bmi", Rc2, (pa_fix - pa_com).unsqueeze(0) + pa_com.unsqueeze(0) - c_pt.unsqueeze(1)) + c_pt.unsqueeze(1)
            # Actually apply Rc2 to aligned C & D coordinates so C/D use their own predicted monomer coords!
            pa_c0 = (pa_fix - pa_com)  # centered A
            C_local = fc_aligned0.unsqueeze(0) + pa_com.unsqueeze(0) - c_pt.unsqueeze(1)
            C_b = torch.einsum("bij,bmj->bmi", Rc2, C_local) + c_pt.unsqueeze(1)
            D_pre = torch.einsum("bij,mj->bmi", Rb, fd_aligned0) + tb.unsqueeze(1) - c_pt.unsqueeze(1)
            D_b = torch.einsum("bij,bmj->bmi", Rc2, D_pre) + c_pt.unsqueeze(1)

            # Energy: A-B, A-D (by C2 symmetry = C-D, C-B!), plus P-P (A-C) & R-R (B-D) steric exclusion!
            e_ab = pr_pair_energy(A_b, fa, B_b, fb)
            e_ad = pr_pair_energy(A_b, fa, D_b, fd)
            d_ac = torch.cdist(A_b[:, fa["ca_l"], :], C_b[:, fc["ca_l"], :])
            e_pp = 5.0 * F.relu(4.5 - d_ac).pow(2).sum(dim=(1, 2))
            d_bd = torch.cdist(B_b[:, fb["bb_l"], :], D_b[:, fd["bb_l"], :])
            e_rr = 5.0 * F.relu(4.5 - d_bd).pow(2).sum(dim=(1, 2))

            ex_ab = sum(F.relu(torch.linalg.norm(B_b[:, rl, :] - A_b[:, pl, :], dim=-1) - 12.0).pow(2) for pl, rl in xl_ab) / len(xl_ab)
            ex_ad = sum(F.relu(torch.linalg.norm(D_b[:, rl, :] - A_b[:, pl, :], dim=-1) - 12.0).pow(2) for pl, rl in xl_ad) / len(xl_ad)

            tot = 2.0 * (e_ab + e_ad) + e_pp + e_rr + 30.0 * (ex_ab + ex_ad)
            if use_saxs:
                p_ca_all = torch.cat([A_b[:, fa["ca_l"], :], C_b[:, fc["ca_l"], :]], dim=1)
                r_s_all = torch.cat([B_b[:, fb["saxs_l"], :], D_b[:, fd["saxs_l"], :]], dim=1)
                pred_I = compute_debye_saxs_complex(p_ca_all, r_s_all)
                tot = tot + 3500.0 * saxs_nuisance_from_I(pred_I, obs_I_noisy)
            return tot, B_b, C_b, D_b

        # Screen all 1024 C2 rings in batches -> top 24 -> jointly refine (B pose + C2 axis + C2 center) for 100 steps!
        with torch.no_grad():
            scs = []
            for s0 in range(0, len(cand_Rb), 32):
                s1 = min(len(cand_Rb), s0 + 32)
                t_b, _, _, _ = eval_c2_rings(cand_Rb[s0:s1], cand_tb[s0:s1], cand_n[s0:s1], cand_c[s0:s1], use_saxs=True)
                scs.append(t_b)
            topi = torch.topk(-torch.cat(scs), k=24).indices

        R0, t0_b = cand_Rb[topi], cand_tb[topi]
        n_var = cand_n[topi].clone().detach().requires_grad_(True)
        c_var = cand_c[topi].clone().detach().requires_grad_(True)
        om = torch.zeros((24, 3), device=DEVICE, requires_grad=True)
        dt = torch.zeros((24, 3), device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([
            {"params": [om, n_var], "lr": 0.04},
            {"params": [dt, c_var], "lr": 0.5},
        ])
        for _ in range(100):
            opt.zero_grad()
            tot, _, _, _ = eval_c2_rings(e7.so3_exp_batch(om) @ R0, t0_b + dt, n_var, c_var, use_saxs=True)
            tot.sum().backward()
            torch.nn.utils.clip_grad_norm_([om, dt, n_var, c_var], 10.0)
            opt.step()

        with torch.no_grad():
            tot_f, B_f, C_f, D_f = eval_c2_rings(e7.so3_exp_batch(om) @ R0, t0_b + dt, n_var, c_var, use_saxs=True)
            order = torch.argsort(tot_f).cpu().numpy()

        dqs = []
        best_xyz = None
        for rk, idx_k in enumerate(order[:5]):
            xyz_c = xyz_obs.copy()
            xyz_c[fb["idx"]] = B_f[idx_k].cpu().numpy()
            xyz_c[fc["idx"]] = C_f[idx_k].cpu().numpy()
            xyz_c[fd["idx"]] = D_f[idx_k].cpu().numpy()
            dq = e1.compute_pr_dockq_aligned(pred, xyz_c, nat, n2p, rmaps, ifaces)["dockq"]
            dqs.append(float(dq))
            if rk == 0:
                best_xyz = xyz_c

        best_rel, rel_d = e7.induced_fit_apo_jaw_relax_gpu(best_xyz, pred, steps=220)
        rel_dq = e1.compute_pr_dockq_aligned(pred, best_rel, nat, n2p, rmaps, ifaces)["dockq"]
        e7.write_minimal_mmcif(CIF_DIR / f"C6_T12_9V7X_{arm_name}_ifrel.cif", pred, best_rel, f"9V7X_{arm_name}")
        res_arms[arm_name] = {"top1": dqs[0], "top5": max(dqs), "ifrel_top1": float(rel_dq), "rel": rel_d}

    e7.write_minimal_mmcif(CIF_DIR / "C6_T12_9V7X_obs.cif", pred, xyz_obs, "9V7X_obs")
    return {
        "cohort": "C6", "tid": "T12", "pdb": "9V7X", "stoich": "2P/2R_C2",
        "obs_dq": B["obs_dq"], "refc_dq": float(refc_dq), "arms": res_arms,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    print("=== EXP 8: MULTI-CHAIN RNA-BRIDGED QUATERNARY SE(3) ASSEMBLY (9XZS 2P/1R & 9V7X 2P/2R C2-RING, ZERO MSA!) ===", flush=True)
    r1 = solve_9xzs()
    print(f"C5 T10 9XZS (2P/1R) | Obs={r1['obs_dq']:.3f} RefC={r1['refc_dq']:.3f} | "
          f"1XL+NS={r1['arms']['1XL_per_copy_NS']['top1']:.3f}(T5={r1['arms']['1XL_per_copy_NS']['top5']:.3f}, IF={r1['arms']['1XL_per_copy_NS']['ifrel_top1']:.3f}, c15={r1['arms']['1XL_per_copy_NS']['rel']['c15_pre']}->{r1['arms']['1XL_per_copy_NS']['rel']['c15_post']}) | "
          f"2XL+NS={r1['arms']['2XL_per_copy_NS']['top1']:.3f}(T5={r1['arms']['2XL_per_copy_NS']['top5']:.3f}, IF={r1['arms']['2XL_per_copy_NS']['ifrel_top1']:.3f}, c15={r1['arms']['2XL_per_copy_NS']['rel']['c15_pre']}->{r1['arms']['2XL_per_copy_NS']['rel']['c15_post']}) | {r1['wall_s']}s", flush=True)
    r2 = solve_9v7x()
    print(f"C6 T12 9V7X (2P/2R) | Obs={r2['obs_dq']:.3f} RefC={r2['refc_dq']:.3f} | "
          f"C2-1XL+NS={r2['arms']['C2_1XL_per_iface_NS']['top1']:.3f}(T5={r2['arms']['C2_1XL_per_iface_NS']['top5']:.3f}, IF={r2['arms']['C2_1XL_per_iface_NS']['ifrel_top1']:.3f}, c15={r2['arms']['C2_1XL_per_iface_NS']['rel']['c15_pre']}->{r2['arms']['C2_1XL_per_iface_NS']['rel']['c15_post']}) | "
          f"C2-2XL+NS={r2['arms']['C2_2XL_per_iface_NS']['top1']:.3f}(T5={r2['arms']['C2_2XL_per_iface_NS']['top5']:.3f}, IF={r2['arms']['C2_2XL_per_iface_NS']['ifrel_top1']:.3f}, c15={r2['arms']['C2_2XL_per_iface_NS']['rel']['c15_pre']}->{r2['arms']['C2_2XL_per_iface_NS']['rel']['c15_post']}) | {r2['wall_s']}s", flush=True)

    out_path = OUT_DIR / "exp8_multichain_assembly_results.json"
    out_path.write_text(json.dumps({"results": [r1, r2]}, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
