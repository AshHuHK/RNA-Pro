#!/usr/bin/env python3
"""Experiment 3 (H800 Differentiable SE(3) Global + Local Binding Pose Search):
Tests 5 strictly separated, zero-MSA SE(3) rigid-body pose-search arms on all 6 SE(3)-rescuable
hard post-cutoff RNP complexes (9KBY, 21CB, 9M7U, 9VVA, 21WE, 9YM9) starting strictly from
unmodified Raw protenix-v2.pt M0_LREL predicted monomers (frozen internal monomer coords!):

  Arm 0: Raw protenix-v2.pt Baseline (M0_LREL Top-1)
  Arm 1: BLIND Physics SE(3) Search (ZERO experimental data! Electrostatics + H-bond + Stacking + Burial + Soft-Core Clash)
  Arm 2: Physics + 1D SAXS Debye I(q) SE(3) Search (reference-derived semi-synthetic SAXS)
  Arm 3: Physics + 1 Sparse Binding Anchor (<= 10 A CA-C1' restraint, e.g. CLIP/crosslink)
  Arm 4: Physics + 1 Sparse Binding Anchor + 1D SAXS (tests whether SAXS breaks rotational SE(3) aliasing around 1 anchor!)
  Arm 5: Physics + 2 Sparse Binding Anchors + 1D SAXS

ZERO peeking at native pose for initialization or Top-1 selection!
Top-1 pose is selected STRICTLY by each arm's own objective; exact sequence-aligned PR-DockQ
is evaluated ONLY AFTER optimization finishes. Uses < 2 GiB VRAM on H800.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import torch

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
sys.path.insert(0, str(SCI_DIR))
import exp1_gpu_exact as e1

DEVICE = e1.DEVICE
OUT_DIR = SCI_DIR / "exp3_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rodrigues_exp_batch(omega: torch.Tensor) -> torch.Tensor:
    """Differentiable SO(3) exponential map: omega (B, 3) -> R (B, 3, 3)."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True).clamp(min=1e-8)  # (B, 1)
    k = omega / theta  # (B, 3)
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)  # (B, 3, 3)
    I = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0).expand_as(K)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    return I + sin_t * K + (1.0 - cos_t) * (K @ K)


def precompute_gpu_target(
    pred_parsed: Dict[str, Any],
    xyz_prot_frame: np.ndarray,
    idx: Dict[str, Any],
    nat_saxs: torch.Tensor,
    anchors: List[Tuple[int, int, float]],
) -> Dict[str, Any]:
    """Pre-pack frozen protein & centered RNA tensors on GPU for blazing-fast batched SE(3) ops."""
    t_xyz = torch.as_tensor(xyz_prot_frame, dtype=torch.float32, device=DEVICE)
    p_all = t_xyz[idx["p_idx"]]
    r_all = t_xyz[idx["r_idx"]]
    r_com = r_all.mean(dim=0)
    r_cen = r_all - r_com

    # Map global atom indices to local indices within r_idx for fast transformation of subsets
    r_global_to_local = {int(g): l for l, g in enumerate(idx["r_idx"].tolist())}
    r_chg_loc = torch.tensor([r_global_to_local[int(g)] for g in idx["r_chg_idx"]], dtype=torch.long, device=DEVICE)
    r_pol_loc = torch.tensor([r_global_to_local[int(g)] for g in idx["r_pol"]], dtype=torch.long, device=DEVICE)
    r_base_loc = torch.tensor([r_global_to_local[int(g)] for g in idx["r_base"]], dtype=torch.long, device=DEVICE)
    r_p_loc = torch.tensor([r_global_to_local[int(g)] for g in idx["r_p"]], dtype=torch.long, device=DEVICE)
    r_c1_loc = torch.tensor([r_global_to_local[int(g)] for g in idx["r_c1"]], dtype=torch.long, device=DEVICE)

    # Subsampled heavy atoms for ultra-fast 2048-pose global screening (full atoms used in Stage 2!)
    p_sub = p_all[:: max(1, len(p_all) // 800)]
    r_sub_loc = torch.arange(0, len(r_cen), max(1, len(r_cen) // 250), dtype=torch.long, device=DEVICE)

    # SAXS precomputed P-P and R-R self-scattering!
    # CRITICAL PHYSICS OPTIMIZATION: Since protein & RNA are rigid bodies, I_PP(q) and I_RR(q) are
    # CONSTANT under SE(3)!! ONLY the cross-term I_PR(q; R, t) depends on (R, t)!!
    # This makes exact differentiable Debye SAXS 10x faster on GPU!
    p_saxs = t_xyz[idx["p_ca"]]
    if len(p_saxs) > 280:
        p_saxs = p_saxs[:: max(1, len(p_saxs) // 280)]
    rb_loc = torch.cat([r_p_loc, r_c1_loc]) if (len(r_p_loc) or len(r_c1_loc)) else r_sub_loc
    if len(rb_loc) > 180:
        rb_loc = rb_loc[:: max(1, len(rb_loc) // 180)]

    wp = 1.0
    wr = 1.2
    n_ps, n_rs = len(p_saxs), len(rb_loc)
    I0_tot = (n_ps * wp + n_rs * wr) ** 2

    q_over_pi = (e1.SAXS_Q_GRID / math.pi)  # (25,)
    d_pp = torch.cdist(p_saxs, p_saxs)
    I_pp = (wp * wp) * torch.sinc(q_over_pi[:, None, None] * d_pp[None, :, :]).sum(dim=(1, 2))
    r_saxs_0 = r_cen[rb_loc]
    d_rr = torch.cdist(r_saxs_0, r_saxs_0)
    I_rr = (wr * wr) * torch.sinc(q_over_pi[:, None, None] * d_rr[None, :, :]).sum(dim=(1, 2))

    # Map anchors to (p_xyz_anchor, r_local_idx, d_nat)
    anc_gpu = []
    for pi_g, ri_g, d_nat in anchors:
        if ri_g in r_global_to_local:
            anc_gpu.append((t_xyz[pi_g].clone(), r_global_to_local[ri_g], float(d_nat)))

    # Pre-identify positive surface patches on protein (ARG/LYS CA positions) for smart global seeding
    p_pos_mask = idx["p_rq_val_t"] > 0.5
    p_pos_xyz = t_xyz[idx["p_rq_idx"]][p_pos_mask] if p_pos_mask.any() else p_saxs

    return {
        "p_all": p_all, "p_sub": p_sub, "p_com": p_all.mean(dim=0),
        "p_ca": t_xyz[idx["p_ca"]], "p_chg": t_xyz[idx["p_chg_idx"]], "p_chg_q": idx["p_chg_q_t"],
        "p_pol": t_xyz[idx["p_pol"]], "p_arom": t_xyz[idx["p_arom"]],
        "p_rq": t_xyz[idx["p_rq_idx"]], "p_rq_val": idx["p_rq_val_t"],
        "p_pos_xyz": p_pos_xyz,
        "r_cen": r_cen, "r_com_obs": r_com, "r_sub_loc": r_sub_loc,
        "r_chg_loc": r_chg_loc, "r_chg_q": idx["r_chg_q_t"],
        "r_pol_loc": r_pol_loc, "r_base_loc": r_base_loc,
        "r_p_loc": r_p_loc, "r_c1_loc": r_c1_loc,
        "p_saxs": p_saxs, "rb_loc": rb_loc, "q_over_pi": q_over_pi,
        "I_pp": I_pp, "I_rr": I_rr, "I0_tot": float(I0_tot),
        "log_nat_saxs": torch.log10(torch.clamp(nat_saxs, min=1e-12)),
        "anchors": anc_gpu,
        "p_rad": float(torch.quantile(torch.linalg.norm(p_all - p_all.mean(dim=0), dim=1), 0.90).item()),
        "r_rad": float(torch.quantile(torch.linalg.norm(r_cen, dim=1), 0.85).item()),
    }


def eval_batch_objective(
    R_batch: torch.Tensor,  # (B, 3, 3)
    t_batch: torch.Tensor,  # (B, 3)
    ctx: Dict[str, Any],
    *,
    use_saxs: bool = False,
    n_anchors: int = 0,
    fast_sub: bool = False,
    clash_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Differentiable batched physical + SAXS + sparse-anchor SE(3) energy on H800 (LOWER = BETTER)."""
    B = R_batch.shape[0]

    # Transform RNA coordinates: X_r(b) = r_cen @ R_b^T + t_b
    def xform(pts: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nj,bij->bni", pts, R_batch) + t_batch[:, None, :]

    # 1. Soft-core clash + attractive shape complementarity (contacts in 3.0-5.5 A)
    if fast_sub:
        r_pts = xform(ctx["r_cen"][ctx["r_sub_loc"]])
        p_pts = ctx["p_sub"]
        scale_c = (len(ctx["r_cen"]) / float(len(ctx["r_sub_loc"]))) * (len(ctx["p_all"]) / float(len(ctx["p_sub"])))
    else:
        r_pts = xform(ctx["r_cen"])
        p_pts = ctx["p_all"]
        scale_c = 1.0

    # Chunk over batch B to keep peak VRAM < 1.5 GiB even on 16k-atom complexes!
    e_clash_l, e_cont_l, e_elec_l, e_hb_l, e_stack_l, e_saxs_l, e_anc_l = [], [], [], [], [], [], []
    p_chg, p_chg_q = ctx["p_chg"], ctx["p_chg_q"]
    r_chg_q = ctx["r_chg_q"]
    p_pol, p_arom = ctx["p_pol"], ctx["p_arom"]

    # Subsample polar/arom mildly during fast_sub only
    pol_p = p_pol[:: max(1, len(p_pol) // 500)] if fast_sub else p_pol[:: max(1, len(p_pol) // 1800)]
    pol_r_loc = ctx["r_pol_loc"][:: max(1, len(ctx["r_pol_loc"]) // 200)] if fast_sub else ctx["r_pol_loc"][:: max(1, len(ctx["r_pol_loc"]) // 700)]
    arom_p = p_arom[:: max(1, len(p_arom) // 400)] if fast_sub else p_arom[:: max(1, len(p_arom) // 1400)]
    base_r_loc = ctx["r_base_loc"][:: max(1, len(ctx["r_base_loc"]) // 180)] if fast_sub else ctx["r_base_loc"][:: max(1, len(ctx["r_base_loc"]) // 600)]

    pol_scale = (len(p_pol) / max(1.0, len(pol_p))) * (len(ctx["r_pol_loc"]) / max(1.0, len(pol_r_loc)))
    stk_scale = (len(p_arom) / max(1.0, len(arom_p))) * (len(ctx["r_base_loc"]) / max(1.0, len(base_r_loc)))

    chunk_b = 16 if fast_sub else 4
    for s0 in range(0, B, chunk_b):
        s1 = min(B, s0 + chunk_b)
        Rb = R_batch[s0:s1]
        tb = t_batch[s0:s1]

        def xf_sub(pts: torch.Tensor) -> torch.Tensor:
            return torch.einsum("nj,bij->bni", pts, Rb) + tb[:, None, :]

        # Heavy-atom clash & shape contacts (soft-core smooth potential!)
        rp = r_pts[s0:s1]
        # Compute cdist against p_pts (s_b, Nr, Np)
        d_pr = torch.cdist(rp, p_pts.unsqueeze(0).expand(s1 - s0, -1, -1))
        # Smooth steric overlap penalty (< 2.7 A), quadratic + soft-core cap per pair
        ov = torch.relu(2.7 - d_pr)
        ec = (ov * ov).sum(dim=(1, 2)) * (0.8 * scale_c)
        # Smooth attractive shape contact well centered at 4.0 A (width ~ 1.1 A), ZERO inside clash zone (< 2.6 A)
        att_w = torch.exp(-0.5 * ((d_pr - 4.2) / 1.1) ** 2) * (d_pr > 2.5).float()
        ect = -0.025 * att_w.sum(dim=(1, 2)) * scale_c
        del d_pr, ov, att_w

        # Screened Debye-Huckel electrostatics (exact smooth function of d!)
        if len(p_chg) > 0 and len(ctx["r_chg_loc"]) > 0:
            rc = xf_sub(ctx["r_cen"][ctx["r_chg_loc"]])
            d_el = torch.cdist(rc, p_chg.unsqueeze(0).expand(s1 - s0, -1, -1))
            d_eff = torch.clamp(d_el, min=2.8)
            qq = r_chg_q[None, :, None] * p_chg_q[None, None, :]
            # Multiply by smooth cutoff envelope at 20 A
            env = torch.sigmoid(2.0 * (20.0 - d_el))
            eel = (16.6 * qq * torch.exp(-d_eff / 8.0) / d_eff * env).sum(dim=(1, 2))
            del d_el, d_eff, env
        else:
            eel = torch.zeros(s1 - s0, device=DEVICE)

        # Smooth Polar H-bond well (centered at 3.05 A, sigma 0.45 A)
        if len(pol_p) > 0 and len(pol_r_loc) > 0:
            rpol = xf_sub(ctx["r_cen"][pol_r_loc])
            d_hb = torch.cdist(rpol, pol_p.unsqueeze(0).expand(s1 - s0, -1, -1))
            ehb = -0.45 * torch.exp(-0.5 * ((d_hb - 3.05) / 0.45) ** 2).sum(dim=(1, 2)) * pol_scale
            del d_hb
        else:
            ehb = torch.zeros(s1 - s0, device=DEVICE)

        # Smooth Aromatic / Cation-pi Base Stacking well (centered at 3.85 A, sigma 0.65 A)
        if len(arom_p) > 0 and len(base_r_loc) > 0:
            rbas = xf_sub(ctx["r_cen"][base_r_loc])
            d_st = torch.cdist(rbas, arom_p.unsqueeze(0).expand(s1 - s0, -1, -1))
            est = -0.18 * torch.exp(-0.5 * ((d_st - 3.85) / 0.65) ** 2).sum(dim=(1, 2)) * stk_scale
            del d_st
        else:
            est = torch.zeros(s1 - s0, device=DEVICE)

        # Differentiable Debye 1D SAXS cross-term I_PR(q; R, t)
        if use_saxs:
            rsx = xf_sub(ctx["r_cen"][ctx["rb_loc"]])
            d_pr_s = torch.cdist(rsx, ctx["p_saxs"].unsqueeze(0).expand(s1 - s0, -1, -1))  # (sb, Nrs, Nps)
            # Evaluate sinc across all 25 q points
            qop = ctx["q_over_pi"]  # (25,)
            # (sb, 25, Nrs, Nps) -> loop over 25 q bins for tiny VRAM footprint!
            I_pr_list = []
            for qi in range(len(qop)):
                I_pr_list.append(torch.sinc(qop[qi] * d_pr_s).sum(dim=(1, 2)))
            I_pr = (2.0 * 1.0 * 1.2) * torch.stack(I_pr_list, dim=-1)  # (sb, 25)
            I_tot = torch.clamp((ctx["I_pp"][None, :] + ctx["I_rr"][None, :] + I_pr) / ctx["I0_tot"], min=1e-12)
            log_diff = torch.log10(I_tot) - ctx["log_nat_saxs"][None, :]
            esx = torch.sqrt(torch.mean(log_diff * log_diff, dim=-1) + 1e-10)
            del d_pr_s, I_pr, I_tot, log_diff
        else:
            esx = torch.zeros(s1 - s0, device=DEVICE)

        # Differentiable Sparse Binding Anchor Flat-Bottom Restraint (<= 10.0 A or d_nat + 2.0 A!)
        if n_anchors > 0 and len(ctx["anchors"]) > 0:
            use_a = ctx["anchors"][:n_anchors]
            eanc = torch.zeros(s1 - s0, device=DEVICE)
            for p_pos, r_loc, d_nat in use_a:
                r_pos = torch.einsum("j,bij->bi", ctx["r_cen"][r_loc], Rb) + tb  # (sb, 3)
                d_a = torch.linalg.norm(r_pos - p_pos[None, :], dim=-1)
                # Realistic experimental upper bound: 10.0 A (flat bottom — doesn't leak exact sub-A distance!)
                viol = torch.relu(d_a - 10.0)
                eanc = eanc + viol * viol
            eanc = eanc / float(len(use_a))
        else:
            eanc = torch.zeros(s1 - s0, device=DEVICE)

        e_clash_l.append(ec); e_cont_l.append(ect); e_elec_l.append(eel)
        e_hb_l.append(ehb); e_stack_l.append(est); e_saxs_l.append(esx); e_anc_l.append(eanc)

    e_clash = torch.cat(e_clash_l)
    e_cont = torch.cat(e_cont_l)
    e_elec = torch.cat(e_elec_l)
    e_hb = torch.cat(e_hb_l)
    e_stack = torch.cat(e_stack_l)
    e_saxs = torch.cat(e_saxs_l)
    e_anc = torch.cat(e_anc_l)

    # Physics energy (lower = better)
    e_phys = clash_weight * e_clash + 1.5 * e_elec + e_hb + e_stack + e_cont
    total = e_phys
    if use_saxs:
        total = total + 1500.0 * e_saxs
    if n_anchors > 0:
        total = total + 8.0 * e_anc

    return total, {
        "total": total, "e_phys": e_phys, "e_clash": e_clash, "e_elec": e_elec,
        "e_hb": e_hb, "e_stack": e_stack, "e_cont": e_cont, "e_saxs": e_saxs, "e_anc": e_anc,
    }


def sample_global_se3_starts(
    ctx: Dict[str, Any], *, n_global: int = 1024, n_anchors: int = 0, seed: int = 2027
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate diverse global SE(3) starting poses covering:
       - Uniform Fibonacci sphere around protein surface (at 2 radial shells so concave clefts are reached!)
       - Positive electrostatic protein patch centers (ARG/LYS patches!)
       - If n_anchors > 0: anchor-centered SO(3) rotational sweep (placing RNA anchor near protein anchor!)
       - Plus the Protenix-v2 baseline pose itself!"""
    rng = np.random.default_rng(seed)
    R_list, t_list = [], []
    p_com = ctx["p_com"].cpu().numpy()
    r_com_obs = ctx["r_com_obs"].cpu().numpy()
    p_rad, r_rad = ctx["p_rad"], ctx["r_rad"]
    p_pos_np = ctx["p_pos_xyz"].cpu().numpy()

    # 1. Include Protenix-v2 starting pose (R=I, t=r_com_obs) + 7 small local perturbations
    R_list.append(np.eye(3))
    t_list.append(r_com_obs.copy())
    for _ in range(7):
        R_list.append(e1.rand_rot(rng) if rng.random() < 0.3 else np.eye(3))
        t_list.append(r_com_obs + rng.normal(0, 4.0, size=3))

    # 2. If sparse anchor(s) provided, seed 512 SO(3) rotations pinned near Anchor 1!
    n_anc_seeds = 512 if (n_anchors > 0 and len(ctx["anchors"]) > 0) else 0
    if n_anc_seeds > 0:
        p_anc0, r_loc0, _ = ctx["anchors"][0]
        p_a0 = p_anc0.cpu().numpy()
        r_a0_cen = ctx["r_cen"][r_loc0].cpu().numpy()
        for _ in range(n_anc_seeds):
            R = e1.rand_rot(rng)
            # Place rotated RNA anchor within ~6 A ball of protein anchor
            jitter = rng.normal(0, 3.0, size=3)
            t = p_a0 + jitter - (r_a0_cen @ R.T)
            R_list.append(R); t_list.append(t)

    # 3. Positive-patch seeded poses (place RNA COM outside randomly sampled ARG/LYS surface residues!)
    n_pos_seeds = min(256, max(64, (n_global - len(R_list)) // 2))
    for _ in range(n_pos_seeds):
        idx_p = int(rng.integers(0, len(p_pos_np)))
        surf_pt = p_pos_np[idx_p]
        outward = surf_pt - p_com
        nrm = float(np.linalg.norm(outward))
        u = outward / nrm if nrm > 1e-4 else np.array([1.0, 0.0, 0.0])
        # Radial offset from surface patch: 0.45..0.95 * r_rad so RNA touches/nests into pocket!
        dist_out = float(rng.uniform(0.35, 0.95) * max(r_rad, 6.0))
        R_list.append(e1.rand_rot(rng))
        t_list.append(surf_pt + dist_out * u)

    # 4. Remaining uniform Fibonacci-sphere global surface coverage around protein
    n_rem = max(0, n_global - len(R_list))
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    for k in range(n_rem):
        z = 1.0 - 2.0 * (k + 0.5) / max(1, n_rem)
        rho = math.sqrt(max(0.0, 1.0 - z * z))
        phi = 2.0 * math.pi * k / golden
        u = np.array([rho * math.cos(phi), rho * math.sin(phi), z], dtype=np.float64)
        rad = float(rng.uniform(0.55, 1.05) * (p_rad + 0.65 * r_rad))
        R_list.append(e1.rand_rot(rng))
        t_list.append(p_com + rad * u)

    R_t = torch.as_tensor(np.asarray(R_list, dtype=np.float32), device=DEVICE)
    t_t = torch.as_tensor(np.asarray(t_list, dtype=np.float32), device=DEVICE)
    return R_t, t_t


def run_se3_search_arm(
    ctx: Dict[str, Any],
    *,
    use_saxs: bool,
    n_anchors: int,
    seed: int,
    n_global: int = 1024,
    n_refine: int = 32,
    n_steps: int = 180,
) -> Tuple[List[np.ndarray], List[float], Dict[str, float]]:
    """Stage 1: Global SE(3) screen (1024 poses) -> Stage 2: Top-32 differentiable Lie-algebra SE(3)
    gradient descent with progressive clash stiffening (0.3 -> 1.5 -> 4.0) -> strict objective ranking!"""
    # Stage 1: Global fast screening (no grad)
    with torch.no_grad():
        R0_all, t0_all = sample_global_se3_starts(ctx, n_global=n_global, n_anchors=n_anchors, seed=seed)
        sc0, _ = eval_batch_objective(
            R0_all, t0_all, ctx, use_saxs=use_saxs, n_anchors=n_anchors, fast_sub=True, clash_weight=0.4
        )
        # Pick top n_refine diverse candidates (greedy min COM separation >= 3 A so we explore distinct basins!)
        order = torch.argsort(sc0).cpu().tolist()
        chosen = []
        chosen_t = []
        for idx_c in order:
            tc = t0_all[idx_c]
            if len(chosen) < n_refine:
                if not chosen_t or min(float(torch.linalg.norm(tc - prev).item()) for prev in chosen_t) >= 2.5:
                    chosen.append(idx_c)
                    chosen_t.append(tc)
            if len(chosen) >= n_refine:
                break
        if len(chosen) < n_refine:
            for idx_c in order:
                if idx_c not in chosen:
                    chosen.append(idx_c)
                if len(chosen) >= n_refine:
                    break
        R_init = R0_all[chosen].clone()
        t_init = t0_all[chosen].clone()

    # Stage 2: Batched Differentiable SE(3) Lie-Algebra Optimization (Adam on omega, dt)
    omega = torch.zeros((n_refine, 3), dtype=torch.float32, device=DEVICE, requires_grad=True)
    dt = torch.zeros((n_refine, 3), dtype=torch.float32, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [omega], "lr": 0.08},
        {"params": [dt], "lr": 0.80},
    ])

    for step in range(n_steps):
        # Progressive clash annealing: soft early (lets RNA slide into clefts!) -> stiff late (resolves clashes!)
        if step < n_steps // 3:
            cw = 0.4
            fast_mode = True
        elif step < (2 * n_steps) // 3:
            cw = 1.5
            fast_mode = True
        else:
            cw = 3.5
            fast_mode = False
        # Cosine LR decay in final third
        if step >= (2 * n_steps) // 3:
            frac = (step - (2 * n_steps) // 3) / max(1, n_steps // 3)
            scale_lr = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = 0.04 * scale_lr
            opt.param_groups[1]["lr"] = 0.40 * scale_lr

        opt.zero_grad()
        R_cur = rodrigues_exp_batch(omega) @ R_init
        t_cur = t_init + dt
        loss_vec, _ = eval_batch_objective(
            R_cur, t_cur, ctx, use_saxs=use_saxs, n_anchors=n_anchors, fast_sub=fast_mode, clash_weight=cw
        )
        loss_vec.sum().backward()
        torch.nn.utils.clip_grad_norm_([omega], 2.0)
        torch.nn.utils.clip_grad_norm_([dt], 10.0)
        opt.step()

    # Final exact full-atom scoring on GPU (strictly by this arm's OWN objective — ZERO peeking!)
    with torch.no_grad():
        R_fin = rodrigues_exp_batch(omega) @ R_init
        t_fin = t_init + dt
        final_tot, comps = eval_batch_objective(
            R_fin, t_fin, ctx, use_saxs=use_saxs, n_anchors=n_anchors, fast_sub=False, clash_weight=3.5
        )
        order_fin = torch.argsort(final_tot).cpu().tolist()
        top5_r_xyz = []
        top5_scores = []
        for rank_i in order_fin[:5]:
            r_new = (ctx["r_cen"] @ R_fin[rank_i].T + t_fin[rank_i]).cpu().numpy().astype(np.float64)
            top5_r_xyz.append(r_new)
            top5_scores.append(float(final_tot[rank_i].item()))
        best_i = order_fin[0]
        diag = {k: round(float(v[best_i].item()), 4) for k, v in comps.items()}
    return top5_r_xyz, top5_scores, diag


def main() -> None:
    t0 = time.perf_counter()
    add7 = json.loads(e1.ADDENDUM_V7.read_text())
    # Run on ALL 6 SE(3)-rescuable hard post-cutoff RNP complexes!
    target_tids = ["T06", "T07", "T08", "T04", "T02", "T10"]  # 9KBY, 21CB, 9M7U, 9VVA, 21WE, 9YM9

    arms_cfg = [
        ("A1_BlindPhys", False, 0),
        ("A2_Phys_SAXS", True, 0),
        ("A3_Phys_1Anc", False, 1),
        ("A4_Phys_1Anc_SAXS", True, 1),
        ("A5_Phys_2Anc_SAXS", True, 2),
    ]

    print(f"=== EXP 3: H800 DIFFERENTIABLE SE(3) POSE SEARCH ON 6 HARD POST-CUTOFF RNPs (ZERO MSA!) ===", flush=True)
    hdr = (
        f"{'TID':3s} {'PDB':4s} | {'Obs':5s} {'Ref2':5s} | "
        f"{'A1_Bld':12s} | {'A2_SAXS':12s} | {'A3_1Anc':12s} | {'A4_1A+S':12s} | {'A5_2A+S':12s} | {'s':4s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    all_res = []
    for tid in target_tids:
        t_tgt = time.perf_counter()
        te = add7["per_target_evaluation"][tid]
        pdb = te["pdb_id"]
        exp_ifaces = te["expected_native_pr_interfaces"]
        nat_parsed = e1.parse_clean_mmcif(e1.REFS_DIR / f"{pdb}_ba1_clean.cif")
        pred_base, pred_equiv = e1.load_cached_c6(tid)

        slots = [(sk, int(s["slot_idx"]), s) for sk in ("u", "v")
                 for s in te["arms"]["M0_LREL"]["sets"][sk]["samples"]
                 if s.get("pr_dockq_equal") is not None and s.get("raw_rank_score") is not None]
        top_sk, top_si, top_rec = max(slots, key=lambda x: float(x[2]["raw_rank_score"]))
        nat_to_pred = top_rec["native_to_pred_chain_map"]
        nat_equiv = {nc: pred_equiv[pc] for nc, pc in nat_to_pred.items()}

        pt_d = torch.load(e1.BLIND_DIR / tid / f"{tid}_blind_coords_4arm_v3.pt", weights_only=True, map_location="cpu")
        xyz_obs = np.asarray(pt_d[f"M0_LREL_{top_sk}"][top_si].numpy(), dtype=np.float64)
        pred_parsed = {**pred_base, "xyz": xyz_obs.copy()}
        res_maps = e1.build_chain_res_maps(pred_parsed, nat_parsed, nat_to_pred)

        # Align obs into native protein frame (pure rigid global frame, zero effect on DockQ!)
        nat_p_ch = [nc for nc, eq in nat_equiv.items() if eq.startswith("PROT:")]
        nat_r_ch = [nc for nc, eq in nat_equiv.items() if eq.startswith("RNA:")]
        Pp, Qp = e1.match_bb_aligned(pred_parsed, nat_parsed, nat_to_pred, res_maps, nat_p_ch)
        Pr, Qr = e1.match_bb_aligned(pred_parsed, nat_parsed, nat_to_pred, res_maps, nat_r_ch)
        Rp, tp = e1.kabsch(Pp, Qp)
        xyz_pf = xyz_obs @ Rp.T + tp

        xyz_ref2 = xyz_pf.copy()
        if len(Pr) >= 3:
            Rr, tr = e1.kabsch(Pr, Qr)
            xyz_ref2[pred_parsed["is_rna"]] = xyz_obs[pred_parsed["is_rna"]] @ Rr.T + tr

        idx = e1.precompute_indices(pred_parsed)
        nat_idx = e1.precompute_indices(nat_parsed)
        nat_t = torch.as_tensor(nat_parsed["xyz"], dtype=torch.float32, device=DEVICE)
        nat_rb = np.concatenate([nat_idx["r_p"], nat_idx["r_c1"]]) if (len(nat_idx["r_p"]) or len(nat_idx["r_c1"])) else nat_idx["r_idx"]
        nat_saxs = e1.debye_saxs_gpu(nat_t[nat_idx["p_ca"]], nat_t[nat_rb])

        # Build 2 well-separated sparse native CA<->C1' anchors (<10 A)
        pca_lut = {(str(pred_parsed["chain"][i]), int(pred_parsed["res_id"][i])): int(i) for i in idx["p_ca"]}
        rc1_lut = {(str(pred_parsed["chain"][i]), int(pred_parsed["res_id"][i])): int(i) for i in idx["r_c1"]}
        d_nc = torch.cdist(nat_t[nat_idx["p_ca"]], nat_t[nat_idx["r_c1"]])
        acands = []
        for pi_l, ri_l in (d_nc < 10.0).nonzero(as_tuple=False).cpu().tolist():
            ni, nj = int(nat_idx["p_ca"][pi_l]), int(nat_idx["r_c1"][ri_l])
            nc_p, nr_p = str(nat_parsed["chain"][ni]), int(nat_parsed["res_id"][ni])
            nc_r, nr_r = str(nat_parsed["chain"][nj]), int(nat_parsed["res_id"][nj])
            if nc_p in res_maps and nr_p in res_maps[nc_p] and nc_r in res_maps and nr_r in res_maps[nc_r]:
                pk = (nat_to_pred[nc_p], res_maps[nc_p][nr_p])
                rk = (nat_to_pred[nc_r], res_maps[nc_r][nr_r])
                if pk in pca_lut and rk in rc1_lut:
                    acands.append((float(d_nc[pi_l, ri_l].item()), pca_lut[pk], rc1_lut[rk]))
        acands.sort(key=lambda x: x[0])
        anchors = []
        if acands:
            d0, pi0, ri0 = acands[0]
            anchors.append((pi0, ri0, d0))
            if len(acands) > 1:
                a2 = max(acands[1:], key=lambda x: float(np.linalg.norm(xyz_ref2[x[2]] - xyz_ref2[ri0])))
                anchors.append((a2[1], a2[2], a2[0]))

        obs_q = e1.compute_pr_dockq_aligned(pred_parsed, xyz_pf, nat_parsed, nat_to_pred, res_maps, exp_ifaces)["dockq"]
        ref2_q = e1.compute_pr_dockq_aligned(pred_parsed, xyz_ref2, nat_parsed, nat_to_pred, res_maps, exp_ifaces)["dockq"]

        ctx = precompute_gpu_target(pred_parsed, xyz_pf, idx, nat_saxs, anchors)
        arm_out = {}
        disp = []
        for a_idx, (aname, u_saxs, n_anc) in enumerate(arms_cfg):
            top5_r, top5_sc, diag = run_se3_search_arm(
                ctx, use_saxs=u_saxs, n_anchors=n_anc, seed=20270101 + 100 * int(tid[1:]) + a_idx
            )
            dqs5 = []
            for r_new in top5_r:
                cand_xyz = xyz_pf.copy()
                cand_xyz[idx["r_idx"]] = r_new
                dqs5.append(e1.compute_pr_dockq_aligned(pred_parsed, cand_xyz, nat_parsed, nat_to_pred, res_maps, exp_ifaces)["dockq"])
            # Also check steric clashes of Top-1
            c_top1 = xyz_pf.copy()
            c_top1[idx["r_idx"]] = top5_r[0]
            p_top1 = e1.score_physics_gpu(c_top1, idx, nat_saxs=nat_saxs, sparse_anchors=anchors)
            arm_out[aname] = {
                "top1_dockq": round(dqs5[0], 4),
                "top5_best_dockq": round(max(dqs5), 4),
                "top5_dockqs": [round(x, 4) for x in dqs5],
                "top1_clash20": p_top1["n_c20"],
                "top1_r_cl22": p_top1["n_r_cl22"],
                "top1_saxs_logrmse": p_top1["saxs_logrmse"],
                "top1_net_q": p_top1["net_q_10A"],
                "diag": diag,
            }
            disp.append(f"{dqs5[0]:.3f}({max(dqs5):.3f})")

        wall_t = time.perf_counter() - t_tgt
        print(
            f"{tid:3s} {pdb:4s} | {obs_q:.3f} {ref2_q:.3f} | "
            + " | ".join(f"{x:12s}" for x in disp)
            + f" | {wall_t:4.1f}",
            flush=True,
        )
        all_res.append({"tid": tid, "pdb_id": pdb, "obs_dockq": round(obs_q, 4), "ref2_dockq": round(ref2_q, 4), "arms": arm_out})
        torch.cuda.empty_cache()

    print("\n=== EXP 3 AGGREGATE SUMMARY (6 HARD POST-CUTOFF RNPs: Top-1 [Top-5 Best] PR-DockQ, ZERO MSA!) ===")
    m_obs = float(np.mean([r["obs_dockq"] for r in all_res]))
    m_ref2 = float(np.mean([r["ref2_dockq"] for r in all_res]))
    p_obs = sum(r["obs_dockq"] >= 0.23 for r in all_res)
    p_ref2 = sum(r["ref2_dockq"] >= 0.23 for r in all_res)
    print(f"  Arm 0 (Raw Protenix-v2 Baseline) : Mean Top1 = {m_obs:.4f} | Pass(>=0.23) = {p_obs}/6")
    print(f"  Rigid 2-Body SE(3) Ceiling (Ref2): Mean      = {m_ref2:.4f} | Pass(>=0.23) = {p_ref2}/6")
    for aname, _, _ in arms_cfg:
        t1s = [r["arms"][aname]["top1_dockq"] for r in all_res]
        t5s = [r["arms"][aname]["top5_best_dockq"] for r in all_res]
        mt1, mt5 = float(np.mean(t1s)), float(np.mean(t5s))
        p1, p5 = sum(x >= 0.23 for x in t1s), sum(x >= 0.23 for x in t5s)
        w1 = sum(x > r["obs_dockq"] + 0.02 for x, r in zip(t1s, all_res))
        print(f"  {aname:32s} : Mean Top1 = {mt1:.4f} ({mt1-m_obs:+.4f}) [Top5 = {mt5:.4f}] | Pass Top1 = {p1}/6 [Top5 = {p5}/6] | Rescued(+0.02)={w1}/6")

    out_p = OUT_DIR / "exp3_h800_se3_pose_search_results.json"
    out_p.write_text(json.dumps({
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_gpu_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "results": all_res,
    }, indent=2), encoding="utf-8")
    print(f"Peak GPU VRAM: {torch.cuda.max_memory_allocated()/1e6:.1f} MB | Wall: {time.perf_counter()-t0:.1f}s | Saved: {out_p}")


if __name__ == "__main__":
    main()
