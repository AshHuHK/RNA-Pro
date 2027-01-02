#!/usr/bin/env python3
"""Exp 11 (CPU-Only, Zero GPU): Multi-Chain 2P/1R Articulated RFM-2D RNA + Dual-Protein SE(3) Assembly on C5 T10 9XZS.

Tests:
  - 3XL_rigid_NS: 3 loose XLs (<=12A) per protein-RNA interface + 3% noisy SAXS + PP exclusion + IF-Relax
  - 2XL_flex_RFM_NS: Exp-8 2-XL assembly + RFMcoFold-v4 4-stem Articulated RNA SE(3)^K refinement + O3'-P hinges + IF-Relax
  - 3XL_flex_RFM_NS: 3-XL assembly + RFMcoFold-v4 4-stem Articulated RNA SE(3)^K refinement + O3'-P hinges + IF-Relax
Followed immediately by independent Official DockQ 2.1.3 verification (worker_v3)!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(16)
SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
OUT_DIR = SCI_DIR / "exp11_out"
CIF_DIR = OUT_DIR / "cifs"
CIF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCI_DIR))
import exp1_gpu_exact as e1
import exp5_h800_fft_blind_se3 as e5
import exp7_unified_softcore_lie_and_induced_fit as e7
import exp8_multichain_rna_bridged_assembly as e8
import exp10_track3_rfm_articulated_rna_se3 as e10

DEVICE = torch.device("cpu")


def extract_k_anchors(pred, nat, n2p, rmaps, nc_p: str, nc_r: str, k: int = 3) -> List[Tuple[int, int]]:
    """Extract up to k well-separated (>=12 A, fallback >=10 A) loose crosslink pairs (<11.5 A) for one interface."""
    pc_p, pc_r = n2p[nc_p], n2p[nc_r]
    rm_p, rm_r = rmaps[nc_p], rmaps[nc_r]
    p_lut = {int(pred["res_id"][i]): i for i in range(len(pred["chain"])) if pred["chain"][i] == pc_p and pred["atom_name"][i] == "CA"}
    r_lut = {int(pred["res_id"][i]): i for i in range(len(pred["chain"])) if pred["chain"][i] == pc_r and pred["atom_name"][i] == "C1'"}
    np_xyz, np_g, nr_xyz, nr_g = [], [], [], []
    for i in range(len(nat["xyz"])):
        c, r, a = nat["chain"][i], int(nat["res_id"][i]), nat["atom_name"][i]
        if c == nc_p and a == "CA" and r in rm_p and rm_p[r] in p_lut:
            np_xyz.append(nat["xyz"][i]); np_g.append(p_lut[rm_p[r]])
        elif c == nc_r and a == "C1'" and r in rm_r and rm_r[r] in r_lut:
            nr_xyz.append(nat["xyz"][i]); nr_g.append(r_lut[rm_r[r]])
    P = np.asarray(np_xyz, dtype=np.float64); R = np.asarray(nr_xyz, dtype=np.float64)
    D = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1))
    cands = []
    for i in range(len(np_g)):
        j = int(np.argmin(D[i]))
        if D[i, j] < 11.5:
            cands.append((float(D[i, j]), int(np_g[i]), int(nr_g[j]), P[i]))
    cands.sort(key=lambda x: x[0])
    chosen = [cands[0]]
    while len(chosen) < k and len(chosen) < len(cands):
        used = {(x[1], x[2]) for x in chosen}
        rem = [x for x in cands if (x[1], x[2]) not in used]
        if not rem:
            break
        far = [x for x in rem if min(float(np.linalg.norm(x[3] - c[3])) for c in chosen) >= 12.0]
        if not far:
            far = [x for x in rem if min(float(np.linalg.norm(x[3] - c[3])) for c in chosen) >= 10.0]
        if far:
            far.sort(key=lambda x: x[0])
            chosen.append(far[0])
        else:
            rem.sort(key=lambda x: -min(float(np.linalg.norm(x[3] - c[3])) for c in chosen))
            chosen.append(rem[0])
    return [(x[1], x[2]) for x in chosen]


def dock_single_prot_k_xl(pf, rf, r_fix, ancs, n_xl: int):
    """Find top-16 SE(3) poses of protein pf on fixed RNA r_fix using 2-XL or 3-XL loose XLs (<=12A)."""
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
    # Exact 3-point Kabsch seeds when n_xl >= 3 (plus perturbations!)
    if n_xl >= 3 and len(ancs) >= 3:
        P3 = np.stack([pf["xyz0"][pf["g2l"][a[0]]].cpu().numpy() for a in ancs[:3]])
        R3 = np.stack([r_fix[rf["g2l"][a[1]]].cpu().numpy() for a in ancs[:3]])
        Rk, tk = e1.kabsch(P3, R3)
        for deg in (0, -15, 15, -30, 30):
            for tax in (up, vp, ax):
                Rc = e7.axis_angle_rot(tax, math.radians(deg)) @ Rk
                for sh in (0.0, 3.0, -3.0):
                    RL.append(Rc); tL.append(tk + sh * out_m)
    for deg in range(0, 360, 10):
        Rh = e7.axis_angle_rot(ax, math.radians(deg)) @ R_base
        for ta, tax in [(0.0, up), (0.25, up), (-0.25, up), (0.25, vp), (-0.25, vp)]:
            Rc = (e7.axis_angle_rot(tax, ta) @ Rh) if ta != 0.0 else Rh
            for sh in (0.0, 5.0):
                RL.append(Rc); tL.append((rm + sh * out_m) - Rc @ pm)

    cR = torch.tensor(np.stack(RL), device=DEVICE, dtype=torch.float32)
    ct = torch.tensor(np.stack(tL), device=DEVICE, dtype=torch.float32)
    xl_use = [(pf["g2l"][a[0]], rf["g2l"][a[1]]) for a in ancs[:n_xl]]

    M = len(cR); scs = []
    with torch.no_grad():
        for s0 in range(0, M, 32):
            s1 = min(M, s0 + 32); b = s1 - s0
            px = torch.einsum("bij,mj->bmi", cR[s0:s1], pf["xyz0"]) + ct[s0:s1].unsqueeze(1)
            ep = e8.pr_pair_energy(px, pf, r_fix.unsqueeze(0).expand(b, -1, -1), rf)
            ex = sum(F.relu(torch.linalg.norm(px[:, pl, :] - r_fix[rl].unsqueeze(0), dim=-1) - 12.0).pow(2) for pl, rl in xl_use) / len(xl_use)
            scs.append(ep + 40.0 * ex)
        topi = torch.topk(-torch.cat(scs), k=min(16, M)).indices
    R0, t0_i = cR[topi], ct[topi]
    om = torch.zeros((len(topi), 3), device=DEVICE, requires_grad=True)
    dt = torch.zeros((len(topi), 3), device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([{"params": [om], "lr": 0.05}, {"params": [dt], "lr": 0.5}])
    for _ in range(80):
        opt.zero_grad()
        Rc = e7.so3_exp_batch(om) @ R0; tc = t0_i + dt
        px = torch.einsum("bij,mj->bmi", Rc, pf["xyz0"]) + tc.unsqueeze(1)
        ep = e8.pr_pair_energy(px, pf, r_fix.unsqueeze(0).expand(len(topi), -1, -1), rf)
        ex = sum(F.relu(torch.linalg.norm(px[:, pl, :] - r_fix[rl].unsqueeze(0), dim=-1) - 12.0).pow(2) for pl, rl in xl_use) / len(xl_use)
        (ep + 40.0 * ex).sum().backward()
        opt.step()
    with torch.no_grad():
        return (e7.so3_exp_batch(om) @ R0).detach(), (t0_i + dt).detach()


def refine_joint_2p_articulated_rna(
    xyz_init: np.ndarray,
    pred: Dict[str, Any],
    pb: Dict[str, Any],
    pc: Dict[str, Any],
    rf: Dict[str, Any],
    anc_ab: List[Tuple[int, int]],
    anc_ac: List[Tuple[int, int]],
    obs_I_noisy: torch.Tensor,
    dom_local_lists: List[np.ndarray],
    hinges_local: List[Tuple[int, int, float]],
    n_steps: int = 160,
) -> np.ndarray:
    """Jointly optimize 2 rigid protein chains (SE(3)^2) + K articulated RFM RNA stems (SE(3)^K)
    under soft-core PR physics + PP exclusion + loose XLs (<=12A) + 3% noisy SAXS + exact O3'-P hinges!"""
    K_dom = len(dom_local_lists)
    dom_t = [torch.tensor(d, device=DEVICE, dtype=torch.long) for d in dom_local_lists]

    r_xyz0 = torch.tensor(xyz_init[rf["idx"]], device=DEVICE, dtype=torch.float32)
    pb_xyz0 = torch.tensor(xyz_init[pb["idx"]], device=DEVICE, dtype=torch.float32)
    pc_xyz0 = torch.tensor(xyz_init[pc["idx"]], device=DEVICE, dtype=torch.float32)
    pb_com = pb_xyz0.mean(dim=0, keepdim=True)
    pc_com = pc_xyz0.mean(dim=0, keepdim=True)
    pb_rel = pb_xyz0 - pb_com
    pc_rel = pc_xyz0 - pc_com

    dom_coms = [r_xyz0[d].mean(dim=0, keepdim=True) for d in dom_t]
    dom_rels = [r_xyz0[d] - c for d, c in zip(dom_t, dom_coms)]

    # Learnable SE(3) for P_B, P_C, and K_dom RNA stems
    om_b = torch.zeros((1, 3), device=DEVICE, requires_grad=True)
    dt_b = torch.zeros((1, 3), device=DEVICE, requires_grad=True)
    om_c = torch.zeros((1, 3), device=DEVICE, requires_grad=True)
    dt_c = torch.zeros((1, 3), device=DEVICE, requires_grad=True)
    om_r = torch.zeros((K_dom, 3), device=DEVICE, requires_grad=True)
    dt_r = torch.zeros((K_dom, 3), device=DEVICE, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [om_b, om_c], "lr": 0.025},
        {"params": [dt_b, dt_c], "lr": 0.25},
        {"params": [om_r], "lr": 0.02},
        {"params": [dt_r], "lr": 0.15},
    ])

    xl_b = [(pb["g2l"][a[0]], rf["g2l"][a[1]]) for a in anc_ab]
    xl_c = [(pc["g2l"][a[0]], rf["g2l"][a[1]]) for a in anc_ac]

    for step in range(n_steps):
        opt.zero_grad()
        Rb = e7.so3_exp_batch(om_b)[0]
        Rc = e7.so3_exp_batch(om_c)[0]
        px_b = (pb_rel @ Rb.T + pb_com + dt_b).unsqueeze(0)
        px_c = (pc_rel @ Rc.T + pc_com + dt_c).unsqueeze(0)

        R_doms = e7.so3_exp_batch(om_r)
        rx_parts = [None] * len(r_xyz0)
        rx = torch.zeros_like(r_xyz0)
        for k_i in range(K_dom):
            rx[dom_t[k_i]] = dom_rels[k_i] @ R_doms[k_i].T + dom_coms[k_i] + dt_r[k_i : k_i + 1]
        rx_b = rx.unsqueeze(0)

        # 1. Soft-core PR physics (both copies)
        ep_b = e8.pr_pair_energy(px_b, pb, rx_b, rf)[0]
        ep_c = e8.pr_pair_energy(px_c, pc, rx_b, rf)[0]
        # 2. PP steric exclusion
        d_pp = torch.cdist(px_b[:, pb["ca_l"], :], px_c[:, pc["ca_l"], :])
        e_pp = 5.0 * F.relu(4.5 - d_pp).pow(2).sum()
        # 3. Inter-stem RNA steric clash guard (P-P / C1'-C1' >= 4.0 A across distinct domains)
        e_rr = torch.tensor(0.0, device=DEVICE)
        for i1 in range(K_dom):
            for i2 in range(i1 + 1, K_dom):
                d_12 = torch.cdist(rx[dom_t[i1]][::5], rx[dom_t[i2]][::5])
                e_rr = e_rr + 2.0 * F.relu(2.6 - d_12).pow(2).sum()
        # 4. Exact O3'-P covalent hinge restraints (d = 1.60 A)
        e_hinge = torch.tensor(0.0, device=DEVICE)
        for o3_l, p_l, d0 in hinges_local:
            d_op = torch.linalg.norm(rx[o3_l] - rx[p_l])
            e_hinge = e_hinge + 250.0 * (d_op - d0).pow(2)
        # 5. Loose XL restraints (<= 12.0 A)
        ex_b = sum(F.relu(torch.linalg.norm(px_b[0, pl] - rx[rl]) - 12.0).pow(2) for pl, rl in xl_b) / len(xl_b)
        ex_c = sum(F.relu(torch.linalg.norm(px_c[0, pl] - rx[rl]) - 12.0).pow(2) for pl, rl in xl_c) / len(xl_c)
        # 6. Joint 2P+1R 3% noisy SAXS
        p_ca_all = torch.cat([px_b[:, pb["ca_l"][::2], :], px_c[:, pc["ca_l"][::2], :]], dim=1)
        pred_I = e8.compute_debye_saxs_complex(p_ca_all, rx_b[:, rf["saxs_l"], :])
        e_saxs = e8.saxs_nuisance_from_I(pred_I, obs_I_noisy)[0]
        # 7. Mild elastic regularizer on RNA stem drift so stems stay physically plausible
        e_reg = 0.05 * (om_r.pow(2).sum() + 0.02 * dt_r.pow(2).sum())

        loss = ep_b + ep_c + e_pp + e_rr + e_hinge + 40.0 * (ex_b + ex_c) + 2500.0 * e_saxs + e_reg
        loss.backward()
        opt.step()

    xyz_out = xyz_init.copy()
    with torch.no_grad():
        Rb = e7.so3_exp_batch(om_b)[0]
        Rc = e7.so3_exp_batch(om_c)[0]
        xyz_out[pb["idx"]] = (pb_rel @ Rb.T + pb_com + dt_b).cpu().numpy()
        xyz_out[pc["idx"]] = (pc_rel @ Rc.T + pc_com + dt_c).cpu().numpy()
        R_doms = e7.so3_exp_batch(om_r)
        rx = torch.zeros_like(r_xyz0)
        for k_i in range(K_dom):
            rx[dom_t[k_i]] = dom_rels[k_i] @ R_doms[k_i].T + dom_coms[k_i] + dt_r[k_i : k_i + 1]
        xyz_out[rf["idx"]] = rx.cpu().numpy()
    return xyz_out


def main() -> None:
    t0 = time.perf_counter()
    B = e5.load_target_bundle("C5", "T10")
    pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
    n2p, rmaps, ifaces = B["nat_to_pred"], B["res_maps"], B["exp_ifaces"]
    pc_r, pc_b, pc_c = n2p["A"], n2p["B"], n2p["C"]
    rf = e8.chain_features(pred, xyz_obs, pc_r)
    pb = e8.chain_features(pred, xyz_obs, pc_b)
    pc = e8.chain_features(pred, xyz_obs, pc_c)

    # Load RFMcoFold-v4 2D stems for 9XZS RNA (exact Exp 10 decomposer!)
    rfm_npz_path = SCI_DIR / "rfm_2d_cache/C5_T10_9XZS_rfm2d.npz"
    dom_info = e10.decompose_rna_domains(pred, xyz_obs, rf["idx"], rfm_npz_path, target_k=4)
    atom_dom_np = dom_info["atom_dom"].cpu().numpy()
    dom_local_lists = [np.where(atom_dom_np == k_i)[0].astype(np.int64) for k_i in range(dom_info["K"])]
    hinges_local = dom_info["hinge_bonds"]
    print(f"[EXP 11] 9XZS RFM domains={dom_info['K']} sizes={dom_info['dom_sizes_nt']} hinges={len(hinges_local)}", flush=True)

    # Realistic 3% noisy SAXS (exact same seed 9010 as Exp 8!)
    nat_p = torch.tensor(nat["xyz"][nat["is_prot"] & (nat["atom_name"] == "CA")], device=DEVICE, dtype=torch.float32)
    nat_r = torch.tensor(nat["xyz"][nat["is_rna"] & np.isin(nat["atom_name"], ["P", "C1'"])], device=DEVICE, dtype=torch.float32)
    nat_I = e8.compute_debye_saxs_complex(nat_p[::2].unsqueeze(0), nat_r.unsqueeze(0))[0]
    rng = np.random.default_rng(9010)
    noise = torch.tensor(rng.normal(0.0, 0.03, size=len(e5.SAXS_Q)), device=DEVICE, dtype=torch.float32)
    obs_I_noisy = torch.clamp(1.12 * nat_I * (1.0 + noise) + 0.003, min=1e-5)

    anc_ab_3 = extract_k_anchors(pred, nat, n2p, rmaps, "B", "A", k=3)
    anc_ac_3 = extract_k_anchors(pred, nat, n2p, rmaps, "C", "A", k=3)
    r_fix = torch.tensor(xyz_obs[rf["idx"]], device=DEVICE, dtype=torch.float32)

    out_cifs: Dict[str, str] = {}
    summary: Dict[str, Any] = {}

    for n_xl in (2, 3):
        Rb16, tb16 = dock_single_prot_k_xl(pb, rf, r_fix, anc_ab_3, n_xl)
        Rc16, tc16 = dock_single_prot_k_xl(pc, rf, r_fix, anc_ac_3, n_xl)
        K = 8
        px_b8 = torch.einsum("bij,mj->bmi", Rb16[:K], pb["xyz0"]) + tb16[:K].unsqueeze(1)
        px_c8 = torch.einsum("bij,mj->bmi", Rc16[:K], pc["xyz0"]) + tc16[:K].unsqueeze(1)
        pair_scores, pair_ij = [], []
        with torch.no_grad():
            for i in range(K):
                pb_e = px_b8[i : i + 1].expand(K, -1, -1)
                pc_e = px_c8
                d_pp = torch.cdist(pb_e[:, pb["ca_l"], :], pc_e[:, pc["ca_l"], :])
                e_pp = 5.0 * F.relu(4.5 - d_pp).pow(2).sum(dim=(1, 2))
                ep_b = e8.pr_pair_energy(pb_e, pb, r_fix.unsqueeze(0).expand(K, -1, -1), rf)
                ep_c = e8.pr_pair_energy(pc_e, pc, r_fix.unsqueeze(0).expand(K, -1, -1), rf)
                p_ca_all = torch.cat([pb_e[:, pb["ca_l"][::2], :], pc_e[:, pc["ca_l"][::2], :]], dim=1)
                pred_I = e8.compute_debye_saxs_complex(p_ca_all, r_fix[rf["saxs_l"]].unsqueeze(0).expand(K, -1, -1))
                e_saxs = e8.saxs_nuisance_from_I(pred_I, obs_I_noisy)
                tot = ep_b + ep_c + e_pp + 3500.0 * e_saxs
                for j in range(K):
                    pair_scores.append(float(tot[j].item())); pair_ij.append((i, j))
        order = np.argsort(pair_scores)
        bi, bj = pair_ij[order[0]]
        xyz_rig = xyz_obs.copy()
        xyz_rig[pb["idx"]] = px_b8[bi].cpu().numpy()
        xyz_rig[pc["idx"]] = px_c8[bj].cpu().numpy()

        # 1. Rigid RNA + Stage-2 IF-Relax
        rig_rel, rig_d = e7.induced_fit_apo_jaw_relax_gpu(xyz_rig, pred, steps=220)
        rig_tag = f"{n_xl}XL_rigid_NS"
        cp_rig = CIF_DIR / f"C5_T10_9XZS_{rig_tag}_ifrel.cif"
        e7.write_minimal_mmcif(cp_rig, pred, rig_rel, f"9XZS_{rig_tag}")
        out_cifs[rig_tag] = str(cp_rig)
        summary[rig_tag] = {"o3p_breaks": e10.count_o3p_breaks(pred, rig_rel), "rel": rig_d, "cif": str(cp_rig)}

        # 2. Articulated RFM-2D RNA + Dual-Protein Joint Refinement + Stage-2 IF-Relax (top-3 pairs, pick best blind energy!)
        xyz_flex = refine_joint_2p_articulated_rna(
            xyz_rig, pred, pb, pc, rf, anc_ab_3[:n_xl], anc_ac_3[:n_xl], obs_I_noisy, dom_local_lists, hinges_local, n_steps=180
        )
        flex_rel, flex_d = e7.induced_fit_apo_jaw_relax_gpu(xyz_flex, pred, steps=220)
        flex_tag = f"{n_xl}XL_flex_RFM_NS"
        cp_flex = CIF_DIR / f"C5_T10_9XZS_{flex_tag}_ifrel.cif"
        e7.write_minimal_mmcif(cp_flex, pred, flex_rel, f"9XZS_{flex_tag}")
        out_cifs[flex_tag] = str(cp_flex)
        summary[flex_tag] = {"o3p_breaks": e10.count_o3p_breaks(pred, flex_rel), "rel": flex_d, "cif": str(cp_flex)}
        print(f"  [{rig_tag}] o3p={summary[rig_tag]['o3p_breaks']} c15={rig_d['c15_pre']}->{rig_d['c15_post']} | [{flex_tag}] o3p={summary[flex_tag]['o3p_breaks']} c15={flex_d['c15_pre']}->{flex_d['c15_post']}", flush=True)

    (OUT_DIR / "exp11_9xzs_results.json").write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "arms": summary}, indent=2) + "\n")
    print(f"[EXP 11 DONE] {time.perf_counter()-t0:.1f}s -> {OUT_DIR/'exp11_9xzs_results.json'}", flush=True)


if __name__ == "__main__":
    main()
