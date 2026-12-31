#!/usr/bin/env python3
"""
Phase 5 Card #2A — Joint-Pose-Preserving Local Cryo-EM (H1) Operators & LocalRel v2.

Hardened per Codex #1 (§55) & Codex #2 (§53):
  1. ZERO global splitting of Protein and RNA (intact 6-DOF alignment only).
  2. Strict `< cutoff` boundary on same-type non-local overlap counting; NEVER excludes
     `< 1.5 A` SG-SG overlaps (only covalent disulfide SG-SG in [1.75, 2.25] A excluded
     from the repulsion target list).
  3. PostHoc_NoEM_Local (em_force_scale == 0.0) provides an exact same-path zero-EM control
     (identical 160-step trust-region + elastic + geometry optimization + LocalRel v2).
  4. Logs dead-zone floor hits, raw EM grad RMS, explicit rigid param magnitudes
     (bounded by 6 A / 20 deg rel and 4 A / 10 deg global), elastic RMS, and realized total RMS.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
if str(P3D) not in sys.path:
    sys.path.insert(0, str(P3D))

from em_density_ops import (
    BandMatchedDensityOp,
    flip_map_handedness_x,
    masked_pearson_cc,
    out_of_box_fraction,
    refine_single_rigid_continuous,
    so3_exp_map,
    whole_box_fft_rigid_search,
)


def same_type_nonlocal_pair_set(
    xyz_np: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    atom_names: Optional[List[str]] = None,
    cutoff: float = 1.5,
) -> set:
    """Return set of (i, j) same-type non-local atom pairs with STRICT Euclidean distance < cutoff A.
    Excludes covalent SG-SG disulfide bonds ONLY when 1.75 <= d <= 2.25 A (so <1.5 A overlaps are NEVER exempted!)."""
    pairs = cKDTree(xyz_np).query_pairs(cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return set()
    i, j = pairs.T
    dists = np.linalg.norm(xyz_np[i] - xyz_np[j], axis=-1)
    strict_m = dists < float(cutoff)
    same_type = (is_p[i] & is_p[j]) | (is_r[i] & is_r[j])
    nonlocal_m = (asym_a[i] != asym_a[j]) | (np.abs(res_a[i] - res_a[j]) > 1)
    m = strict_m & same_type & nonlocal_m
    ii, jj, dd = i[m], j[m], dists[m]
    out = set()
    for a, b, d in zip(ii.tolist(), jj.tolist(), dd.tolist()):
        if atom_names is not None and atom_names[a] == "SG" and atom_names[b] == "SG" and (1.75 <= d <= 2.25):
            continue
        out.add((min(a, b), max(a, b)))
    return out


def _build_pr_pairs(cur_np: np.ndarray, p_idx_np: np.ndarray, r_idx_np: np.ndarray, rad: float, device: torch.device):
    tp = cKDTree(cur_np[p_idx_np])
    tr = cKDTree(cur_np[r_idx_np])
    nbrs = tp.query_ball_tree(tr, r=rad)
    pi_l, ri_l = [], []
    for k, lst in enumerate(nbrs):
        if lst:
            pa = int(p_idx_np[k])
            for m in lst:
                pi_l.append(pa)
                ri_l.append(int(r_idx_np[m]))
    if not pi_l:
        return None, None
    return torch.tensor(pi_l, dtype=torch.long, device=device), torch.tensor(ri_l, dtype=torch.long, device=device)


def _build_same_nonlocal_pairs(
    cur_np: np.ndarray,
    xyz0_np: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    atom_names: Optional[List[str]],
    same_cut: float,
    rad: float,
    device: torch.device,
):
    ps = cKDTree(cur_np).query_pairs(rad, output_type="ndarray")
    if len(ps) == 0:
        return None, None, None
    si, sj = ps.T
    same_t = (is_p[si] & is_p[sj]) | (is_r[si] & is_r[sj])
    nonloc = (asym_a[si] != asym_a[sj]) | (np.abs(res_a[si] - res_a[sj]) > 1)
    m = same_t & nonloc
    si, sj = si[m], sj[m]
    if len(si) == 0:
        return None, None, None
    d_init = np.linalg.norm(xyz0_np[si] - xyz0_np[sj], axis=-1)
    # Only exempt genuine disulfide covalent bonds (1.75 <= d_init <= 2.25 A)
    if atom_names is not None:
        keep = np.array(
            [not (atom_names[a] == "SG" and atom_names[b] == "SG" and 1.75 <= d <= 2.25) for a, b, d in zip(si, sj, d_init)],
            dtype=bool,
        )
        si, sj, d_init = si[keep], sj[keep], d_init[keep]
    if len(si) == 0:
        return None, None, None
    floor_d = np.where(d_init >= same_cut, same_cut, np.maximum(d_init, 1.85))
    return (
        torch.tensor(si, dtype=torch.long, device=device),
        torch.tensor(sj, dtype=torch.long, device=device),
        torch.tensor(floor_d, dtype=torch.float32, device=device),
    )


def blind_local_clash_relief_v2(
    xyz0_np: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    device: torch.device,
    *,
    atom_names: Optional[List[str]] = None,
    steps: int = 350,
    lr: float = 0.03,
    pr_cut: float = 2.35,
    same_cut: float = 2.15,
    refresh_every: int = 70,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministic blind local distance-restraint clash-relief v2 (ZERO native info!).
    Uses sparse cKDTree pair refreshes for BOTH PR repulsion (<2.35 A) and same-type non-local
    steric protection (<2.15 A, exempting only covalent SG-SG in [1.75, 2.25] A)."""
    t0 = time.perf_counter()
    p_idx_np = np.where(is_p)[0]
    r_idx_np = np.where(is_r)[0]
    tp, tr = cKDTree(xyz0_np[p_idx_np]), cKDTree(xyz0_np[r_idx_np])
    nbrs22 = tp.query_ball_tree(tr, r=2.2)
    cl22 = sum(len(x) for x in nbrs22)
    if cl22 == 0:
        return xyz0_np.copy(), {
            "triggered": False, "init_pr_lt22": 0, "move_rms_A": 0.0,
            "max_move_A": 0.0, "wall_s": round(time.perf_counter() - t0, 3),
        }

    clash_atoms_set = set()
    for k, lst in enumerate(nbrs22):
        if lst:
            clash_atoms_set.add(int(p_idx_np[k]))
            for m in lst:
                clash_atoms_set.add(int(r_idx_np[m]))
    clash_atoms_np = np.array(sorted(clash_atoms_set), dtype=np.int64)
    tc = cKDTree(xyz0_np[clash_atoms_np])
    d_to_cl_np, _ = tc.query(xyz0_np)
    tether_w = torch.tensor(np.where(d_to_cl_np < 8.0, 0.02, 5.0), dtype=torch.float32, device=device)

    x0 = torch.tensor(xyz0_np, dtype=torch.float32, device=device)

    pairs_loc = cKDTree(xyz0_np).query_pairs(4.5, output_type="ndarray")
    li, lj = pairs_loc.T
    same_local = (asym_a[li] == asym_a[lj]) & (np.abs(res_a[li] - res_a[lj]) <= 1)
    li, lj = li[same_local], lj[same_local]
    d0_loc = np.linalg.norm(xyz0_np[li] - xyz0_np[lj], axis=-1)
    is_cov = d0_loc < 1.85
    ti_cov = torch.tensor(li[is_cov], dtype=torch.long, device=device)
    tj_cov = torch.tensor(lj[is_cov], dtype=torch.long, device=device)
    td0_cov = torch.tensor(d0_loc[is_cov], dtype=torch.float32, device=device)
    ti_loc = torch.tensor(li[~is_cov], dtype=torch.long, device=device)
    tj_loc = torch.tensor(lj[~is_cov], dtype=torch.long, device=device)
    td0_loc = torch.tensor(d0_loc[~is_cov], dtype=torch.float32, device=device)

    pairs_med = cKDTree(xyz0_np).query_pairs(6.5, output_type="ndarray")
    mi, mj = pairs_med.T
    same_med = (asym_a[mi] == asym_a[mj]) & (np.abs(res_a[mi] - res_a[mj]) >= 2) & (np.abs(res_a[mi] - res_a[mj]) <= 6)
    mi, mj = mi[same_med], mj[same_med]
    ti_med = torch.tensor(mi, dtype=torch.long, device=device)
    tj_med = torch.tensor(mj, dtype=torch.long, device=device)
    td0_med = torch.tensor(np.linalg.norm(xyz0_np[mi] - xyz0_np[mj], axis=-1), dtype=torch.float32, device=device)

    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    pi_pr = ri_pr = ti_sn = tj_sn = tfloor_sn = None

    for st in range(steps):
        if st % refresh_every == 0:
            cur_np = x.detach().cpu().numpy()
            pi_pr, ri_pr = _build_pr_pairs(cur_np, p_idx_np, r_idx_np, 4.5, device)
            ti_sn, tj_sn, tfloor_sn = _build_same_nonlocal_pairs(
                cur_np, xyz0_np, is_p, is_r, asym_a, res_a, atom_names, same_cut, 3.8, device
            )
        opt.zero_grad()
        d_cov = torch.linalg.norm(x[ti_cov] - x[tj_cov] + 1e-8, dim=-1)
        loss_cov = 5000.0 * ((d_cov - td0_cov) ** 2).sum()
        d_loc = torch.linalg.norm(x[ti_loc] - x[tj_loc] + 1e-8, dim=-1)
        loss_loc = 200.0 * ((d_loc - td0_loc) ** 2).sum()
        d_med = torch.linalg.norm(x[ti_med] - x[tj_med] + 1e-8, dim=-1)
        loss_med = 10.0 * ((d_med - td0_med) ** 2).sum()
        loss_pr = torch.tensor(0.0, device=device)
        if pi_pr is not None and len(pi_pr) > 0:
            d_pr = torch.linalg.norm(x[pi_pr] - x[ri_pr] + 1e-8, dim=-1)
            loss_pr = 95.0 * (torch.relu(pr_cut - d_pr) ** 2).sum()
        loss_sn = torch.tensor(0.0, device=device)
        if ti_sn is not None and len(ti_sn) > 0:
            d_sn = torch.linalg.norm(x[ti_sn] - x[tj_sn] + 1e-8, dim=-1)
            loss_sn = 110.0 * (torch.relu(tfloor_sn - d_sn) ** 2).sum()
        loss_teth = (tether_w * ((x - x0) ** 2).sum(dim=-1)).sum()
        loss = (loss_cov + loss_loc + loss_med + loss_pr + loss_sn + loss_teth) / float(len(x0))
        loss.backward()
        opt.step()

    out_np = x.detach().cpu().numpy()
    assert np.isfinite(out_np).all(), "Non-finite LocalRel v2 coordinates!"
    rm = float(np.sqrt(np.mean(np.sum((out_np - xyz0_np) ** 2, axis=-1))))
    mx = float(np.max(np.linalg.norm(out_np - xyz0_np, axis=-1)))
    return out_np, {
        "triggered": True,
        "init_pr_lt22": int(cl22),
        "move_rms_A": round(rm, 4),
        "max_move_A": round(mx, 3),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def lock_handedness_and_dock_intact_6dof(
    coords_batch: torch.Tensor,  # [B, N, 3]
    weights: torch.Tensor,       # [N]
    h1_dict: Dict[str, Any],
    device: torch.device,
    *,
    n_rot: int = 256,
    top_k: int = 6,
    seed: int = 20261228,
) -> Dict[str, Any]:
    """Blindly lock E3 handedness (orig vs mirrored_x on H1 ONLY) and perform intact 6-DOF
    whole-complex alignment (ZERO splitting, det(R)=+1) for every sample in coords_batch."""
    B = int(coords_batch.shape[0])
    h1_mir = flip_map_handedness_x(h1_dict)
    variants = [("orig", h1_dict), ("mirrored_x", h1_mir)]

    hand_results = {}
    for h_name, md in variants:
        op = BandMatchedDensityOp(md["shape"], md["origin"], md["voxel"], f_pass=md["f_pass_invA"], f_cut=md["f_cut_invA"], device=device)
        obs = torch.tensor(md["vol"], dtype=torch.float32, device=device)
        ccs = []
        fits = []
        for bi in range(B):
            x = coords_batch[bi].to(device=device, dtype=torch.float32)
            starts = whole_box_fft_rigid_search(x, weights.to(device), obs, op, n_rot=n_rot, top_k=top_k, seed=seed + bi * 31)
            best_fit = None
            for st in starts:
                rf = refine_single_rigid_continuous(x, weights.to(device), obs, op, st["R"], st["t"], steps=35)
                oob = float(out_of_box_fraction(rf["coords"], op.origin, op.voxel, op.shape).item())
                rf["oob"] = oob
                if best_fit is None or rf["cc"] > best_fit["cc"]:
                    best_fit = rf
            ccs.append(float(best_fit["cc"]))
            fits.append(best_fit)
        hand_results[h_name] = {"mean_cc": float(np.mean(ccs)), "ccs": ccs, "fits": fits}

    cc_orig = hand_results["orig"]["mean_cc"]
    cc_mir = hand_results["mirrored_x"]["mean_cc"]
    chosen = "orig" if cc_orig >= cc_mir else "mirrored_x"
    margin = abs(cc_orig - cc_mir)
    ambig = margin < 0.01
    chosen_fits = hand_results[chosen]["fits"]
    return {
        "chosen_hand": chosen,
        "cc_orig_mean": round(cc_orig, 5),
        "cc_mir_mean": round(cc_mir, 5),
        "margin": round(margin, 5),
        "ambig": ambig,
        "fits": chosen_fits,
    }


def posthoc_trust_region_local_em(
    xyz_init_map_np: np.ndarray,
    weights_np: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    obs_vol: Optional[torch.Tensor],
    op: BandMatchedDensityOp,
    device: torch.device,
    *,
    atom_names: Optional[List[str]] = None,
    steps: int = 160,
    max_rel_trans_A: float = 6.0,
    max_rel_rot_deg: float = 20.0,
    max_all_trans_A: float = 4.0,
    max_all_rot_deg: float = 10.0,
    em_force_scale: float = 1.5,
    deadzone_floor: float = 1e-5,
    lr_rigid: float = 0.04,
    lr_elast: float = 0.012,
    apply_local_rel_v2: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Joint-pose-preserving trust-region local EM refinement (NO global splitting!).

    Note on bounds: max_rel_trans_A/max_rel_rot_deg and max_all_trans_A/max_all_rot_deg bound
    the explicit rigid parameters (t_rel, w_rel, t_all, w_all) via tanh; realized total
    displacement after elastic dx_elast and LocalRel v2 is logged explicitly.
    When em_force_scale == 0.0 (or obs_vol is None), runs the exact same-path PostHoc_NoEM_Local control.
    """
    t0 = time.perf_counter()
    x0 = torch.tensor(xyz_init_map_np, dtype=torch.float32, device=device)
    w_elec = torch.tensor(weights_np, dtype=torch.float32, device=device)
    p_idx_np = np.where(is_p)[0]
    r_idx_np = np.where(is_r)[0]
    r_idx = torch.tensor(r_idx_np, dtype=torch.long, device=device)
    c_all = x0.mean(dim=0, keepdim=True).detach()
    c_r = x0[r_idx].mean(dim=0, keepdim=True).detach()
    x0_rel_base = x0.detach().clone()

    pairs_loc = cKDTree(xyz_init_map_np).query_pairs(4.5, output_type="ndarray")
    li, lj = pairs_loc.T
    same_local = (asym_a[li] == asym_a[lj]) & (np.abs(res_a[li] - res_a[lj]) <= 1)
    li, lj = li[same_local], lj[same_local]
    d0_loc = np.linalg.norm(xyz_init_map_np[li] - xyz_init_map_np[lj], axis=-1)
    is_cov = d0_loc < 1.85
    ti_cov = torch.tensor(li[is_cov], dtype=torch.long, device=device)
    tj_cov = torch.tensor(lj[is_cov], dtype=torch.long, device=device)
    td0_cov = torch.tensor(d0_loc[is_cov], dtype=torch.float32, device=device)
    ti_loc = torch.tensor(li[~is_cov], dtype=torch.long, device=device)
    tj_loc = torch.tensor(lj[~is_cov], dtype=torch.long, device=device)
    td0_loc = torch.tensor(d0_loc[~is_cov], dtype=torch.float32, device=device)

    pairs_med = cKDTree(xyz_init_map_np).query_pairs(6.5, output_type="ndarray")
    mi, mj = pairs_med.T
    same_med = (asym_a[mi] == asym_a[mj]) & (np.abs(res_a[mi] - res_a[mj]) >= 2) & (np.abs(res_a[mi] - res_a[mj]) <= 6)
    mi, mj = mi[same_med], mj[same_med]
    ti_med = torch.tensor(mi, dtype=torch.long, device=device)
    tj_med = torch.tensor(mj, dtype=torch.long, device=device)
    td0_med = torch.tensor(np.linalg.norm(xyz_init_map_np[mi] - xyz_init_map_np[mj], axis=-1), dtype=torch.float32, device=device)

    max_all_rad = math.radians(max_all_rot_deg)
    max_rel_rad = math.radians(max_rel_rot_deg)
    u_w_all = torch.zeros(3, device=device, requires_grad=True)
    u_t_all = torch.zeros(3, device=device, requires_grad=True)
    u_w_rel = torch.zeros(3, device=device, requires_grad=True)
    u_t_rel = torch.zeros(3, device=device, requires_grad=True)
    dx_elast = torch.zeros_like(x0, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [u_w_all, u_t_all, u_w_rel, u_t_rel], "lr": lr_rigid},
        {"params": [dx_elast], "lr": lr_elast},
    ])

    def _bounded_vec(u: torch.Tensor, lim: float) -> torch.Tensor:
        nrm = u.norm().clamp_min(1e-8)
        return u * (lim * torch.tanh(nrm / max(lim, 1e-6)) / nrm)

    use_em = (obs_vol is not None) and (float(em_force_scale) != 0.0)
    with torch.no_grad():
        cc_init = float(masked_pearson_cc(op.simulate(x0, w_elec), obs_vol, mask=None).item()) if obs_vol is not None else None

    pi_pr = ri_pr = ti_sn = tj_sn = tfloor_sn = None
    em_rms_all: List[float] = []
    floor_hits = 0

    for st in range(steps):
        opt.zero_grad()
        w_rel = _bounded_vec(u_w_rel, max_rel_rad)
        t_rel = _bounded_vec(u_t_rel, max_rel_trans_A)
        w_all = _bounded_vec(u_w_all, max_all_rad)
        t_all = _bounded_vec(u_t_all, max_all_trans_A)
        R_rel = so3_exp_map(w_rel)
        R_all = so3_exp_map(w_all)

        x_mid = x0_rel_base.clone()
        x_mid[r_idx] = torch.einsum("ij,nj->ni", R_rel, x0_rel_base[r_idx] - c_r) + c_r + t_rel[None, :]
        x_cur = torch.einsum("ij,nj->ni", R_all, x_mid - c_all) + c_all + t_all[None, :] + dx_elast

        if st % 40 == 0:
            cur_np = x_cur.detach().cpu().numpy()
            pi_pr, ri_pr = _build_pr_pairs(cur_np, p_idx_np, r_idx_np, 4.5, device)
            ti_sn, tj_sn, tfloor_sn = _build_same_nonlocal_pairs(
                cur_np, xyz_init_map_np, is_p, is_r, asym_a, res_a, atom_names, 2.15, 3.8, device
            )

        if use_em:
            x_det = x_cur.detach().clone().requires_grad_(True)
            cc_t = masked_pearson_cc(op.simulate(x_det, w_elec), obs_vol, mask=None)
            (g_em,) = torch.autograd.grad(-cc_t, x_det)
            g_em = torch.nan_to_num(g_em.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            g_rms = g_em.norm(dim=-1).square().mean().sqrt()
            g_rms_f = float(g_rms.item())
            em_rms_all.append(g_rms_f)
            if g_rms_f < deadzone_floor:
                floor_hits += 1
            g_norm = g_em / g_rms.clamp_min(deadzone_floor)
            loss_em = em_force_scale * (g_norm * x_cur).sum() / float(len(x0))
        else:
            loss_em = torch.tensor(0.0, device=device)

        d_cov = torch.linalg.norm(x_cur[ti_cov] - x_cur[tj_cov] + 1e-8, dim=-1)
        loss_cov = 4000.0 * ((d_cov - td0_cov) ** 2).sum()
        d_loc = torch.linalg.norm(x_cur[ti_loc] - x_cur[tj_loc] + 1e-8, dim=-1)
        loss_loc = 150.0 * ((d_loc - td0_loc) ** 2).sum()
        d_med = torch.linalg.norm(x_cur[ti_med] - x_cur[tj_med] + 1e-8, dim=-1)
        loss_med = 12.0 * ((d_med - td0_med) ** 2).sum()
        loss_pr = torch.tensor(0.0, device=device)
        if pi_pr is not None and len(pi_pr) > 0:
            d_pr = torch.linalg.norm(x_cur[pi_pr] - x_cur[ri_pr] + 1e-8, dim=-1)
            loss_pr = 95.0 * (torch.relu(2.35 - d_pr) ** 2).sum()
        loss_sn = torch.tensor(0.0, device=device)
        if ti_sn is not None and len(ti_sn) > 0:
            d_sn = torch.linalg.norm(x_cur[ti_sn] - x_cur[tj_sn] + 1e-8, dim=-1)
            loss_sn = 110.0 * (torch.relu(tfloor_sn - d_sn) ** 2).sum()
        loss_elast = 5.0 * (dx_elast ** 2).sum()
        loss_geom = (loss_cov + loss_loc + loss_med + loss_pr + loss_sn + loss_elast) / float(len(x0))

        loss = loss_em + loss_geom
        loss.backward()
        opt.step()

    with torch.no_grad():
        w_rel = _bounded_vec(u_w_rel, max_rel_rad)
        t_rel = _bounded_vec(u_t_rel, max_rel_trans_A)
        w_all = _bounded_vec(u_w_all, max_all_rad)
        t_all = _bounded_vec(u_t_all, max_all_trans_A)
        R_rel = so3_exp_map(w_rel)
        R_all = so3_exp_map(w_all)
        x_mid = x0_rel_base.clone()
        x_mid[r_idx] = torch.einsum("ij,nj->ni", R_rel, x0_rel_base[r_idx] - c_r) + c_r + t_rel[None, :]
        x_pre = torch.einsum("ij,nj->ni", R_all, x_mid - c_all) + c_all + t_all[None, :] + dx_elast
        cc_pre = float(masked_pearson_cc(op.simulate(x_pre, w_elec), obs_vol, mask=None).item()) if obs_vol is not None else None
        pre_np = x_pre.cpu().numpy()

    rel_meta = {}
    if apply_local_rel_v2:
        fin_np, rel_meta = blind_local_clash_relief_v2(
            pre_np, is_p, is_r, asym_a, res_a, device, atom_names=atom_names
        )
    else:
        fin_np = pre_np

    with torch.no_grad():
        cc_fin = float(masked_pearson_cc(op.simulate(torch.tensor(fin_np, device=device), w_elec), obs_vol, mask=None).item()) if obs_vol is not None else None

    # Realized relative RNA-to-Protein centroid shift (after elastic + LocalRel v2!)
    dp0 = xyz_init_map_np[r_idx_np].mean(0) - xyz_init_map_np[p_idx_np].mean(0)
    dp1 = fin_np[r_idx_np].mean(0) - fin_np[p_idx_np].mean(0)
    realized_rel_shift_A = float(np.linalg.norm(dp1 - dp0))

    meta = {
        "em_enabled": use_em,
        "em_force_scale": float(em_force_scale),
        "cc_init": round(cc_init, 5) if cc_init is not None else None,
        "cc_pre_rel": round(cc_pre, 5) if cc_pre is not None else None,
        "cc_final": round(cc_fin, 5) if cc_fin is not None else None,
        "param_rel_trans_A": round(float(t_rel.norm().item()), 3),
        "param_rel_rot_deg": round(float(math.degrees(w_rel.norm().item())), 2),
        "param_all_trans_A": round(float(t_all.norm().item()), 3),
        "param_all_rot_deg": round(float(math.degrees(w_all.norm().item())), 2),
        "elast_rms_A": round(float(dx_elast.detach().norm(dim=-1).square().mean().sqrt().item()), 3),
        "realized_rel_centroid_shift_A": round(realized_rel_shift_A, 3),
        "realized_total_move_rms_A": round(float(np.sqrt(np.mean(np.sum((fin_np - xyz_init_map_np) ** 2, axis=-1)))), 3),
        "em_raw_grad_rms_mean": round(float(np.mean(em_rms_all)), 6) if em_rms_all else 0.0,
        "em_deadzone_floor_hits": int(floor_hits),
        "local_rel_v2": rel_meta,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return fin_np, meta
