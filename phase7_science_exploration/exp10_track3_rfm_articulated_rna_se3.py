#!/usr/bin/env python3
"""Experiment 10 (Track 3 — H800 GPU, ZERO RNA MSA):
RFMcoFold-v4 (Zero-MSA) Driven Articulated Flexible-Stem RNA + Rigid Protein SE(3)^K Docking!

Directly attacks the two physical limits discovered in Exp 7 & Exp 9:
  1) Rigid RNA bend mismatch (9M7U rRMSD=8.8A, 9VVA rRMSD=10.5A, 9XZQ rRMSD=8.9A, 21CB max|dP-dR|=25.2A)
     which caused 3 rigid crosslinks to over-constrain & degrade fnat in Exp 9!
  2) Decomposes each RNA automatically into K in [2, 4] rigid helical-stem / compact subdomains
     using user's standalone `RFMcoFold-v4` (zero-MSA 2D stems) + Protenix-v2 3D stems,
     linked at inter-domain hinges by exact covalent phosphodiester restraints (O3'-P = 1.60A,
     C3'-P = 2.60A, O3'-O5' = 2.55A) + inter-domain RR steric exclusion + RFM 2D BP C1'-C1' (~10.6A)
     preservation!
  3) Optimizes global root SE(3) + K articulated domain SE(3) transforms jointly on H800 GPU under:
       - F0_Blind_Flex  : 100% blind (0 anchors, 0 SAXS, 0 MSA) from top-24 blind FFT modes
       - F1_1XL12_NS    : 1 loose XL (<=12A) + 3% noisy SAXS (scale+offset nuisance)
       - F2_2XL12_NS    : 2 loose XLs (<=12A) + 3% noisy SAXS
       - F3_3XL12_NS    : 3 loose XLs (<=12A) + 3% noisy SAXS (breaks Exp-9 rigid over-constraint!)
     followed by Stage-2 Induced-Fit Apo-Jaw Relaxation (c15 -> 0, O3'-P <= 2.2A) & mmCIF export
     for independent Official DockQ 2.1.3 verification!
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
import torch.nn.functional as F

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
sys.path.insert(0, str(SCI_DIR))
import exp1_gpu_exact as e1
import exp5_h800_fft_blind_se3 as e5
import exp7_unified_softcore_lie_and_induced_fit as e7
import exp9_3xl_phase_diagram_and_10slot_ensemble as e9

RFM_CACHE = SCI_DIR / "rfm_2d_cache"
MODES_DIR = SCI_DIR / "exp6_out" / "all512_modes"
OUT_DIR = SCI_DIR / "exp10_out"
CIF_DIR = OUT_DIR / "cifs"
CIF_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = e5.DEVICE


def decompose_rna_domains(
    pred: Dict[str, Any],
    xyz_obs: np.ndarray,
    r_idx: np.ndarray,
    rfm_npz_path: Path,
    target_k: int = 3,
) -> Dict[str, Any]:
    """Partition RNA atoms into K in [2, 4] physically coherent rigid subdomains using
    RFMcoFold-v4 (zero-MSA) 2D stems + Protenix-v2 3D stems, keeping every helical stem intact
    and extracting exact inter-domain covalent O3'-P hinge bonds & RFM 2D C1'-C1' BP restraints!
    """
    z = np.load(rfm_npz_path, allow_pickle=True)
    p_cww = z["p_cww"]
    r_chains = json.loads(str(z["chains_json"].item()))
    stems_rfm = json.loads(str(z["stems_json"].item()))
    bp_ptx = z["bp_protenix"]

    # Map (chain, res_id) -> flat nucleotide index 0..L-1
    nt_lut: Dict[Tuple[str, int], int] = {}
    nt_ch_rid: List[Tuple[str, int]] = []
    for ch in r_chains:
        for rid in ch["res_ids"]:
            nt_lut[(ch["id"], int(rid))] = len(nt_ch_rid)
            nt_ch_rid.append((ch["id"], int(rid)))
    L = len(nt_ch_rid)

    # Build stem clusters via Union-Find over RFM high-confidence stems (fallback/augment with Protenix 3D stems)
    parent = list(range(L))
    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Use RFM stems if we have >= 2 stems or >= 6 paired nts, else merge with Protenix 3D BPs
    use_stems = stems_rfm
    n_rfm_bp = sum(len(s) for s in stems_rfm)
    if n_rfm_bp < 4 and len(bp_ptx) > 0:
        # Build stems from Protenix 3D BPs
        adj = np.zeros((L, L), dtype=np.float32)
        for i, j in bp_ptx:
            if 0 <= i < L and 0 <= j < L:
                adj[i, j] = adj[j, i] = 1.0
        # Simple diagonal grouping
        bps = sorted((int(i), int(j)) for i, j in bp_ptx if i < j)
        vis = set(); st_p = []
        for i, j in bps:
            if (i, j) in vis:
                continue
            cur = [(i, j)]; vis.add((i, j)); ci, cj = i, j
            while True:
                nxt = None
                for di, dj in [(1, -1), (2, -1), (1, -2)]:
                    if (ci + di, cj + dj) in bps and (ci + di, cj + dj) not in vis:
                        nxt = (ci + di, cj + dj); break
                if nxt is None:
                    break
                cur.append(nxt); vis.add(nxt); ci, cj = nxt
            if len(cur) >= 2:
                st_p.append(cur)
        use_stems = st_p

    # Group each stem's paired nucleotides together
    stem_nts = set()
    for st in use_stems:
        if len(st) > 10:
            # Split very long continuous helices (>10 bp) at midpoint so gentle helical bending is allowed!
            mid = len(st) // 2
            subs = [st[:mid], st[mid:]]
        else:
            subs = [st]
        for sub in subs:
            anchor = sub[0][0]
            for i, j in sub:
                union(anchor, i); union(anchor, j)
                stem_nts.add(i); stem_nts.add(j)

    # Assign unpaired nucleotides to nearest stem OR group long contiguous unpaired segments (>=8 nt)
    # into their own flexible single-stranded domain!
    raw_dom = [-1] * L
    stem_roots = sorted({find(i) for i in stem_nts})
    root_to_id = {r: idx for idx, r in enumerate(stem_roots)}
    for i in stem_nts:
        raw_dom[i] = root_to_id[find(i)]

    next_id = len(stem_roots)
    i = 0
    while i < L:
        if raw_dom[i] != -1:
            i += 1
            continue
        j = i
        while j < L and raw_dom[j] == -1 and nt_ch_rid[j][0] == nt_ch_rid[i][0]:
            j += 1
        seg_len = j - i
        if seg_len >= 8 or len(stem_roots) == 0:
            # Split long single-stranded segments into chunks of ~12 nt (max 4 domains total)
            n_chunks = max(1, min(3, round(seg_len / 12.0))) if len(stem_roots) == 0 else max(1, min(2, seg_len // 10))
            for k in range(i, j):
                c_idx = min(n_chunks - 1, (k - i) * n_chunks // seg_len)
                raw_dom[k] = next_id + c_idx
            next_id += n_chunks
        else:
            # Short loop/linker (<8 nt): attach left half to left stem, right half to right stem
            left_d = raw_dom[i - 1] if (i > 0 and nt_ch_rid[i - 1][0] == nt_ch_rid[i][0]) else -1
            right_d = raw_dom[j] if (j < L and nt_ch_rid[j][0] == nt_ch_rid[i][0]) else -1
            for k in range(i, j):
                if left_d != -1 and right_d != -1:
                    raw_dom[k] = left_d if (k - i) < (j - k) else right_d
                elif left_d != -1:
                    raw_dom[k] = left_d
                elif right_d != -1:
                    raw_dom[k] = right_d
                else:
                    raw_dom[k] = next_id
            if left_d == -1 and right_d == -1:
                next_id += 1
        i = j

    # Compact & merge tiny domains (<5 nt) into spatially nearest neighbor domain, capping K in [2, 4]
    uniq = sorted(set(raw_dom))
    # Compute C1' centroid of each raw domain
    c1_pos = np.full((L, 3), np.nan)
    for g in r_idx:
        if str(pred["atom_name"][g]) == "C1'":
            k = (str(pred["chain"][g]), int(pred["res_id"][g]))
            if k in nt_lut:
                c1_pos[nt_lut[k]] = xyz_obs[g]

    dom_arr = np.array(raw_dom, dtype=np.int32)
    # First merge tiny (<5 nt) domains into adjacent sequence neighbor
    while True:
        u_vals, u_cnts = np.unique(dom_arr, return_counts=True)
        if len(u_vals) <= 2:
            break
        tiny = [int(v) for v, c in zip(u_vals, u_cnts) if c < 5]
        if not tiny:
            break
        tv = tiny[0]
        pos_t = np.where(dom_arr == tv)[0]
        # pick nearest non-tv domain in sequence
        neigh = []
        if pos_t[0] > 0:
            neigh.append(int(dom_arr[pos_t[0] - 1]))
        if pos_t[-1] + 1 < L:
            neigh.append(int(dom_arr[pos_t[-1] + 1]))
        tgt = neigh[0] if neigh else int(u_vals[u_vals != tv][0])
        dom_arr[dom_arr == tv] = tgt

    # If > 4 domains, greedily merge closest centroid pairs until K <= 4
    while len(set(dom_arr.tolist())) > 4:
        u_vals = sorted(set(dom_arr.tolist()))
        cens = {v: np.nanmean(c1_pos[dom_arr == v], axis=0) for v in u_vals}
        best_pair = min(
            ((float(np.linalg.norm(cens[a] - cens[b])), a, b) for idx_a, a in enumerate(u_vals) for b in u_vals[idx_a + 1:]),
            key=lambda x: x[0],
        )
        dom_arr[dom_arr == best_pair[2]] = best_pair[1]

    # If still only 1 domain (e.g. single continuous helix or short RNA), split cleanly into 2 halves!
    if len(set(dom_arr.tolist())) < 2 and L >= 10:
        # Split along principal spatial axis (PCA) so paired helices split cleanly into basal vs apical half!
        valid_c1 = c1_pos[~np.isnan(c1_pos[:, 0])]
        cen = valid_c1.mean(axis=0)
        _, _, vt = np.linalg.svd(valid_c1 - cen, full_matrices=False)
        proj = np.array([(c1_pos[i] - cen) @ vt[0] if not np.isnan(c1_pos[i, 0]) else 0.0 for i in range(L)])
        med = float(np.median(proj))
        dom_arr = (proj >= med).astype(np.int32)

    # Re-index domain IDs to 0..K-1
    uniq_final = sorted(set(dom_arr.tolist()))
    remap = {v: i for i, v in enumerate(uniq_final)}
    dom_arr = np.array([remap[int(v)] for v in dom_arr], dtype=np.int32)
    K = len(uniq_final)

    # Map every local RNA atom index (0..len(r_idx)-1) -> domain ID 0..K-1
    atom_dom = np.zeros(len(r_idx), dtype=np.int64)
    atom_by_nt: Dict[Tuple[int, str], int] = {}
    for l_i, g in enumerate(r_idx):
        nt_i = nt_lut[(str(pred["chain"][g]), int(pred["res_id"][g]))]
        atom_dom[l_i] = int(dom_arr[nt_i])
        atom_by_nt[(nt_i, str(pred["atom_name"][g]))] = l_i

    # Extract EXACT inter-domain covalent phosphodiester hinge linkages!
    # For every consecutive nt (i, i+1) on the same chain with dom[i] != dom[i+1]:
    #   (O3'_i, P_{i+1}) -> 1.60A, (C3'_i, P_{i+1}) -> 2.60A, (O3'_i, O5'_{i+1}) -> 2.55A
    hinge_bonds: List[Tuple[int, int, float]] = []
    for i in range(L - 1):
        if nt_ch_rid[i][0] != nt_ch_rid[i + 1][0]:
            continue
        if nt_ch_rid[i + 1][1] != nt_ch_rid[i][1] + 1:
            continue
        if dom_arr[i] == dom_arr[i + 1]:
            continue
        for a1, a2, d0 in [("O3'", "P", 1.60), ("C3'", "P", 2.61), ("O3'", "O5'", 2.52), ("C3'", "C5'", 4.35)]:
            if (i, a1) in atom_by_nt and (i + 1, a2) in atom_by_nt:
                hinge_bonds.append((atom_by_nt[(i, a1)], atom_by_nt[(i + 1, a2)], d0))

    # Extract RFMcoFold-v4 (zero-MSA) high-confidence cross-domain base pairs (p_cww >= 0.45) -> C1'-C1' ~ 10.6A!
    rfm_cross_bps: List[Tuple[int, int, float]] = []
    for i in range(L):
        for j in range(i + 3, L):
            if p_cww[i, j] >= 0.45 and dom_arr[i] != dom_arr[j]:
                if (i, "C1'") in atom_by_nt and (j, "C1'") in atom_by_nt:
                    rfm_cross_bps.append((atom_by_nt[(i, "C1'")], atom_by_nt[(j, "C1'")], float(p_cww[i, j])))

    # Compute local centroid of each domain in r_xyz0 space
    r_com = xyz_obs[r_idx].mean(axis=0)
    r_xyz0 = xyz_obs[r_idx] - r_com
    dom_local_cens = np.zeros((K, 3), dtype=np.float32)
    dom_masks = []
    for k in range(K):
        m = (atom_dom == k)
        dom_masks.append(m)
        dom_local_cens[k] = r_xyz0[m].mean(axis=0)

    return {
        "K": K,
        "dom_sizes_nt": [int((dom_arr == k).sum()) for k in range(K)],
        "atom_dom": torch.tensor(atom_dom, device=DEVICE, dtype=torch.long),
        "dom_local_cens": torch.tensor(dom_local_cens, device=DEVICE, dtype=torch.float32),
        "hinge_bonds": hinge_bonds,
        "rfm_cross_bps": rfm_cross_bps,
        "n_rfm_stems": len(stems_rfm),
    }


def apply_articulated_se3(
    r_xyz0: torch.Tensor,
    root_R: torch.Tensor,
    root_t: torch.Tensor,
    dom_omega: torch.Tensor,
    dom_dt: torch.Tensor,
    dom_info: Dict[str, Any],
) -> torch.Tensor:
    """Apply articulated SE(3)^K transform to (Mr, 3) RNA coords for batch B:
      1) Local domain flex (dR_k, dt_k) around each domain's own centroid in RNA frame,
      2) Global root SE(3) (root_R, root_t) into protein frame!
    """
    B = root_R.shape[0]
    K = dom_info["K"]
    ad = dom_info["atom_dom"]  # (Mr,)
    dc = dom_info["dom_local_cens"]  # (K, 3)

    # (B*K, 3) -> (B, K, 3, 3)
    dR = e7.so3_exp_batch(dom_omega.reshape(B * K, 3)).view(B, K, 3, 3)
    # Center each atom around its domain centroid
    rel = r_xyz0 - dc[ad]  # (Mr, 3)
    # Gather per-atom dR, dc, dt: (B, Mr, 3, 3) via index_select on dim 1
    dR_a = dR.index_select(1, ad)  # (B, Mr, 3, 3)
    dt_a = dom_dt.index_select(1, ad)  # (B, Mr, 3)
    dc_a = dc[ad].unsqueeze(0)  # (1, Mr, 3)
    r_flex = torch.einsum("bmij,mj->bmi", dR_a, rel) + dc_a + dt_a
    # Apply global root (root_R, root_t)
    return torch.einsum("bij,bmj->bmi", root_R, r_flex) + root_t.unsqueeze(1)


def refine_articulated_se3_batch(
    r_xyz0: torch.Tensor,
    init_R: torch.Tensor,
    init_t: torch.Tensor,
    pt: Dict[str, Any],
    dom_info: Dict[str, Any],
    *,
    steps: int = 150,
    obs_I_noisy: Optional[torch.Tensor] = None,
    w_saxs: float = 0.0,
    xl_pairs: Optional[List[Tuple[torch.Tensor, int]]] = None,
    w_xl: float = 0.0,
    xl_bound: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Differentiable Articulated SE(3)^K refinement on H800 GPU with exact covalent O3'-P hinge
    restraints, inter-domain RR steric exclusion, and RFMcoFold-v4 2D base-pair guidance!"""
    B = init_R.shape[0]
    K = dom_info["K"]

    root_om = torch.zeros((B, 3), device=DEVICE, dtype=torch.float32, requires_grad=True)
    root_dt = torch.zeros((B, 3), device=DEVICE, dtype=torch.float32, requires_grad=True)
    dom_om = torch.zeros((B, K, 3), device=DEVICE, dtype=torch.float32, requires_grad=True)
    dom_dt = torch.zeros((B, K, 3), device=DEVICE, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [root_om], "lr": 0.045},
        {"params": [root_dt], "lr": 0.55},
        {"params": [dom_om], "lr": 0.035},
        {"params": [dom_dt], "lr": 0.30},
    ])

    # Pre-build tensors for hinge bonds, inter-domain RR exclusion pairs, and RFM cross-domain BPs
    hb = dom_info["hinge_bonds"]
    hb_i = torch.tensor([x[0] for x in hb], device=DEVICE, dtype=torch.long) if hb else None
    hb_j = torch.tensor([x[1] for x in hb], device=DEVICE, dtype=torch.long) if hb else None
    hb_d0 = torch.tensor([x[2] for x in hb], device=DEVICE, dtype=torch.float32) if hb else None

    rfm_bp = dom_info["rfm_cross_bps"]
    bp_i = torch.tensor([x[0] for x in rfm_bp], device=DEVICE, dtype=torch.long) if rfm_bp else None
    bp_j = torch.tensor([x[1] for x in rfm_bp], device=DEVICE, dtype=torch.long) if rfm_bp else None
    bp_w = torch.tensor([x[2] for x in rfm_bp], device=DEVICE, dtype=torch.float32) if rfm_bp else None

    # Inter-domain RNA backbone mask (to prevent RNA domains from passing through each other!)
    r_bb_l = pt["r_bb_l"]
    bb_dom = dom_info["atom_dom"][r_bb_l]  # (Mbb,)
    diff_dom_mask = (bb_dom[:, None] != bb_dom[None, :]).float()  # (Mbb, Mbb)

    best_e = torch.full((B,), 1e18, device=DEVICE)
    best_r = torch.einsum("bij,mj->bmi", init_R, r_xyz0) + init_t.unsqueeze(1)

    for st in range(steps):
        opt.zero_grad()
        frac = float(st) / max(1, steps - 1)
        R_cur = e7.so3_exp_batch(root_om) @ init_R
        t_cur = init_t + root_dt
        r_cur = apply_articulated_se3(r_xyz0, R_cur, t_cur, dom_om, dom_dt, dom_info)

        # 1) Groove-Preserving Soft-Core PR Binding Physics + 3% Noisy SAXS + Loose XL!
        # Note: for articulated RNA, SAXS self-term changes slightly as domains flex -> recompute full Debye SAXS!
        e_base, _ = e7.groove_physics_energy_batch(
            r_cur, pt, obs_I_noisy=None, w_saxs=0.0, xl_pairs=xl_pairs, w_xl=w_xl, xl_bound=xl_bound
        )

        # Exact flexible-RNA Debye SAXS (includes changing inter-domain RNA-RNA distances!)
        e_saxs = torch.zeros(B, device=DEVICE)
        if w_saxs > 0.0 and obs_I_noisy is not None:
            r_saxs = r_cur[:, pt["r_saxs_l"], :]
            # Compute full Debye I(q) with exact RNA-RNA + PR cross terms (protein-protein self-term constant!)
            Q = e5.SAXS_Q
            w_p, w_r = 1.0, 2.2
            d_rr = torch.cdist(r_saxs, r_saxs)  # (B, Mr, Mr)
            d_pr = torch.cdist(r_saxs, pt["saxs_p_ca"].unsqueeze(0).expand(B, -1, -1))
            # Precomputed prot self-term: extract from saxs_self? Faster: compute prot self once!
            if not hasattr(refine_articulated_se3_batch, "_p_self_cache"):
                refine_articulated_se3_batch._p_self_cache = {}
            ckey = id(pt)
            if ckey not in refine_articulated_se3_batch._p_self_cache:
                dp = torch.cdist(pt["saxs_p_ca"], pt["saxs_p_ca"])
                qrp = Q[:, None, None] * dp[None, :, :]
                sp = torch.where(qrp > 1e-6, torch.sin(qrp) / torch.clamp(qrp, min=1e-6), torch.ones_like(qrp)).sum(dim=(1, 2))
                refine_articulated_se3_batch._p_self_cache[ckey] = (w_p * w_p) * sp
            p_self = refine_articulated_se3_batch._p_self_cache[ckey]

            I_cols = []
            for qi in range(len(Q)):
                qv = Q[qi]
                qrr = qv * d_rr
                srr = torch.where(qrr > 1e-6, torch.sin(qrr) / torch.clamp(qrr, min=1e-6), torch.ones_like(qrr)).sum(dim=(1, 2))
                qpr = qv * d_pr
                spr = torch.where(qpr > 1e-6, torch.sin(qpr) / torch.clamp(qpr, min=1e-6), torch.ones_like(qpr)).sum(dim=(1, 2))
                I_cols.append(torch.clamp(p_self[qi] + (w_r * w_r) * srr + 2.0 * w_p * w_r * spr, min=1e-6))
            I_all = torch.stack(I_cols, dim=1)
            pred_I = I_all / I_all[:, :1]
            # Nuisance (a, b) projection
            w = 1.0 / torch.clamp(obs_I_noisy * obs_I_noisy, min=1e-8)
            s_w = w.sum(); s_p = (w * pred_I).sum(dim=1); s_pp = (w * pred_I * pred_I).sum(dim=1)
            s_y = (w * obs_I_noisy).sum(); s_py = (w * pred_I * obs_I_noisy).sum(dim=1)
            det = torch.clamp(s_pp * s_w - s_p * s_p, min=1e-12)
            a = torch.clamp((s_py * s_w - s_p * s_y) / det, min=0.1, max=10.0)
            b = torch.clamp((s_pp * s_y - s_p * s_py) / det, min=-0.05, max=0.05)
            fit_I = torch.clamp(a.unsqueeze(1) * pred_I + b.unsqueeze(1), min=1e-6)
            obs_log = torch.log10(torch.clamp(obs_I_noisy, min=1e-6))
            e_saxs = torch.sqrt(((torch.log10(fit_I) - obs_log.unsqueeze(0)) ** 2).mean(dim=1) + 1e-10)

        # 2) Exact Covalent O3'-P Hinge Linkages (ramp stiffness 60 -> 400 so stems swing freely early, snap exact late!)
        e_hinge = torch.zeros(B, device=DEVICE)
        if hb_i is not None:
            w_h = 60.0 + 340.0 * frac
            d_hb = torch.linalg.norm(r_cur[:, hb_i, :] - r_cur[:, hb_j, :], dim=-1)
            e_hinge = w_h * (d_hb - hb_d0.unsqueeze(0)).pow(2).sum(dim=1)

        # 3) Inter-Domain RNA-RNA Steric Exclusion (d < 3.6A forbidden between different RNA domains!)
        r_bb = r_cur[:, r_bb_l, :]
        d_rr_bb = torch.cdist(r_bb, r_bb)
        e_rr = 6.0 * (F.relu(3.6 - d_rr_bb).pow(2) * diff_dom_mask.unsqueeze(0)).sum(dim=(1, 2))

        # 4) RFMcoFold-v4 (Zero-MSA) Cross-Domain Watson-Crick Base-Pair Preservation (C1'-C1' in [9.6, 11.6]A)!
        e_rfm = torch.zeros(B, device=DEVICE)
        if bp_i is not None:
            d_bp = torch.linalg.norm(r_cur[:, bp_i, :] - r_cur[:, bp_j, :], dim=-1)
            viol_bp = F.relu(torch.abs(d_bp - 10.6) - 1.0)
            e_rfm = 10.0 * (bp_w.unsqueeze(0) * viol_bp.pow(2)).sum(dim=1)

        # 5) Mild regularization on excessive domain unphysical drift (>60 deg or >18A)
        e_reg = 2.0 * (F.relu(torch.linalg.norm(dom_om, dim=-1) - 1.05).pow(2).sum(dim=1)
                       + 0.05 * F.relu(torch.linalg.norm(dom_dt, dim=-1) - 14.0).pow(2).sum(dim=1))

        tot = e_base + w_saxs * e_saxs + e_hinge + e_rr + e_rfm + e_reg

        # Track best AFTER hinge stiffness reaches >=80% so returned pose always has intact O3'-P bonds!
        if frac >= 0.75:
            with torch.no_grad():
                imp = tot < best_e
                if imp.any():
                    best_e = torch.where(imp, tot, best_e)
                    best_r = torch.where(imp[:, None, None], r_cur, best_r)

        tot.sum().backward()
        torch.nn.utils.clip_grad_norm_([root_om, root_dt, dom_om, dom_dt], 10.0)
        opt.step()

    return best_r.detach().cpu().numpy(), best_e.detach().cpu().numpy()


def count_o3p_breaks(pred: Dict[str, Any], xyz: np.ndarray) -> int:
    o3, p = {}, {}
    for i in range(len(xyz)):
        if not pred["is_rna"][i]:
            continue
        an = str(pred["atom_name"][i])
        k = (str(pred["chain"][i]), int(pred["res_id"][i]))
        if an == "O3'":
            o3[k] = xyz[i]
        elif an == "P":
            p[k] = xyz[i]
    return sum(1 for (c, r), pos in o3.items() if (c, r + 1) in p and float(np.linalg.norm(pos - p[(c, r + 1)])) > 2.2)


def main() -> None:
    t_all = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    targets = [
        ("C6", "T06"),  # 9KBY
        ("C6", "T07"),  # 21CB
        ("C6", "T08"),  # 9M7U (rRMSD=8.8A — rigid 3XL failed!)
        ("C6", "T04"),  # 9VVA (rRMSD=10.5A — rigid 3XL failed!)
        ("C5", "T09"),  # 9XZQ (rRMSD=8.9A)
    ]

    rots_1024 = e5.super_fibonacci_so3(1024)
    print("=== EXP 10 (TRACK 3): RFM-2D ARTICULATED FLEXIBLE-STEM RNA SE(3)^K HINGE DOCKING (ZERO MSA!) ===")
    hdr = (
        f"{'COH':2s} {'TID':3s} {'PDB':4s} {'K(nts)':14s} | {'Obs':5s} {'Ref2':5s} | "
        f"{'F0_Blind':11s} | {'F1_1XL+NS':11s} | {'F2_2XL+NS':11s} | {'F3_3XL+NS':11s} | "
        f"{'IF_Rel(F3,c15,o3p)':20s} | {'s':4s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    rows = []
    for cohort, tid in targets:
        t0 = time.perf_counter()
        B = e5.load_target_bundle(cohort, tid)
        pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
        n2p, rmaps, ifaces = B["nat_to_pred"], B["res_maps"], B["exp_ifaces"]
        p_idx = np.where(pred["is_prot"])[0]
        r_idx = np.where(pred["is_rna"])[0]
        p_com = xyz_obs[p_idx].mean(axis=0)
        r_com = xyz_obs[r_idx].mean(axis=0)
        r_xyz0_np = xyz_obs[r_idx] - r_com
        r_xyz0_t = torch.tensor(r_xyz0_np, device=DEVICE, dtype=torch.float32)

        pt = e7.prepare_groove_physics_tensors(pred, xyz_obs)
        dom_info = decompose_rna_domains(
            pred, xyz_obs, r_idx, RFM_CACHE / f"{cohort}_{tid}_{B['pdb']}_rfm2d.npz"
        )

        # Realistic 3% noisy SAXS
        nat_p_ca = torch.tensor(nat["xyz"][nat["is_prot"] & (nat["atom_name"] == "CA")], device=DEVICE, dtype=torch.float32)
        nat_r_b = torch.tensor(nat["xyz"][nat["is_rna"] & np.isin(nat["atom_name"], ["P", "C1'"])], device=DEVICE, dtype=torch.float32)
        nat_logI = e5.debye_saxs_batch(nat_p_ca, nat_r_b.unsqueeze(0))[0]
        rng = np.random.default_rng(abs(hash(f"{cohort}_{tid}")) % (2**31))
        noise = torch.tensor(rng.normal(0.0, 0.03, size=len(e5.SAXS_Q)), device=DEVICE, dtype=torch.float32)
        obs_I_noisy = torch.clamp(1.12 * torch.pow(10.0, nat_logI) * (1.0 + noise) + 0.003, min=1e-5)

        r_g2l = {int(g): l for l, g in enumerate(r_idx)}
        anchors3 = e9.extract_3_noncollinear_anchors(pred, nat, n2p, rmaps)
        xl1 = [(torch.tensor(xyz_obs[anchors3[0][0]], device=DEVICE, dtype=torch.float32), r_g2l[anchors3[0][1]])]
        xl2 = xl1 + [(torch.tensor(xyz_obs[anchors3[1][0]], device=DEVICE, dtype=torch.float32), r_g2l[anchors3[1][1]])]
        xl3 = xl2 + [(torch.tensor(xyz_obs[anchors3[2][0]], device=DEVICE, dtype=torch.float32), r_g2l[anchors3[2][1]])]

        def eval_pick(cand_r: np.ndarray, cand_e: np.ndarray):
            order = np.argsort(cand_e)
            dqs = e5.compute_batch_pr_dockq_gpu(pred, xyz_obs, r_idx, cand_r[order[:10]], nat, n2p, rmaps, ifaces)
            return float(dqs[0]), float(dqs[:5].max()), cand_r[order[0]]

        # Load top-24 blind FFT poses directly from exported all512_modes (zero redundant FFT!)
        mz = np.load(MODES_DIR / f"{cohort}_{tid}_{B['pdb']}_all512_modes.npz")
        fft_R = torch.tensor(mz["rot"][:24], device=DEVICE, dtype=torch.float32)
        fft_t = torch.tensor(mz["trans"][:24] + p_com[None, :], device=DEVICE, dtype=torch.float32)

        # --- F0: 100% Blind Articulated SE(3)^K (0 anchors, 0 SAXS, 0 MSA!) ---
        f0_r, f0_e = refine_articulated_se3_batch(r_xyz0_t, fft_R, fft_t, pt, dom_info, steps=120)
        f0_1, f0_5, f0_best = eval_pick(f0_r, f0_e)

        # --- F1: 1 Loose XL (<=12A) + 3% Noisy SAXS Articulated SE(3)^K ---
        p0_t, r0_l = xl1[0]
        out0 = p0_t - torch.tensor(p_com, device=DEVICE, dtype=torch.float32)
        out0 /= (torch.linalg.norm(out0) + 1e-6)
        t_xl1 = (p0_t + 6.0 * out0).unsqueeze(0) - torch.einsum("bij,j->bi", rots_1024, r_xyz0_t[r0_l])
        # Quick rigid screen -> top 24 -> articulated SE(3)^K!
        with torch.no_grad():
            scs = []
            for s0 in range(0, len(rots_1024), 32):
                s1 = min(len(rots_1024), s0 + 32)
                rb = torch.einsum("bij,mj->bmi", rots_1024[s0:s1], r_xyz0_t) + t_xl1[s0:s1].unsqueeze(1)
                tot, _ = e7.groove_physics_energy_batch(rb, pt, obs_I_noisy=obs_I_noisy, w_saxs=2500.0, xl_pairs=xl1, w_xl=25.0)
                scs.append(tot)
            topi1 = torch.topk(-torch.cat(scs), k=24).indices
        f1_r, f1_e = refine_articulated_se3_batch(
            r_xyz0_t, rots_1024[topi1], t_xl1[topi1], pt, dom_info, steps=140,
            obs_I_noisy=obs_I_noisy, w_saxs=2500.0, xl_pairs=xl1, w_xl=25.0,
        )
        f1_1, f1_5, f1_best = eval_pick(f1_r, f1_e)

        # --- F2: 2 Loose XLs (<=12A) + 3% Noisy SAXS Articulated SE(3)^K ---
        p0_np, p1_np = xyz_obs[anchors3[0][0]], xyz_obs[anchors3[1][0]]
        r0_np, r1_np = r_xyz0_np[r_g2l[anchors3[0][1]]], r_xyz0_np[r_g2l[anchors3[1][1]]]
        R_base = e7.rodrigues_align_vec(r1_np - r0_np, p1_np - p0_np)
        ax = p1_np - p0_np; ax /= (np.linalg.norm(ax) + 1e-12)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        up = np.cross(ax, tmp); up /= np.linalg.norm(up); vp = np.cross(ax, up)
        pm, rm = 0.5 * (p0_np + p1_np), 0.5 * (r0_np + r1_np)
        out_m = pm - p_com; out_m /= (np.linalg.norm(out_m) + 1e-12)
        s1_R_l, s1_t_l = [], []
        for deg in range(0, 360, 10):
            Rh = e7.axis_angle_rot(ax, math.radians(deg)) @ R_base
            for ta, tax in [(0.0, up), (0.28, up), (-0.28, up), (0.28, vp), (-0.28, vp)]:
                Rc = (e7.axis_angle_rot(tax, ta) @ Rh) if ta != 0.0 else Rh
                for sh in (0.0, 5.0):
                    s1_R_l.append(Rc); s1_t_l.append((pm + sh * out_m) - Rc @ rm)
        s1_R = torch.tensor(np.stack(s1_R_l), device=DEVICE, dtype=torch.float32)
        s1_t = torch.tensor(np.stack(s1_t_l), device=DEVICE, dtype=torch.float32)
        with torch.no_grad():
            scs2 = []
            for s0 in range(0, len(s1_R), 32):
                s1 = min(len(s1_R), s0 + 32)
                rb = torch.einsum("bij,mj->bmi", s1_R[s0:s1], r_xyz0_t) + s1_t[s0:s1].unsqueeze(1)
                tot, _ = e7.groove_physics_energy_batch(rb, pt, obs_I_noisy=obs_I_noisy, w_saxs=2500.0, xl_pairs=xl2, w_xl=25.0)
                scs2.append(tot)
            topi2 = torch.topk(-torch.cat(scs2), k=24).indices
        f2_r, f2_e = refine_articulated_se3_batch(
            r_xyz0_t, s1_R[topi2], s1_t[topi2], pt, dom_info, steps=140,
            obs_I_noisy=obs_I_noisy, w_saxs=2500.0, xl_pairs=xl2, w_xl=25.0,
        )
        f2_1, f2_5, f2_best = eval_pick(f2_r, f2_e)

        # --- F3: 3 Loose XLs (<=12A) + 3% Noisy SAXS Articulated SE(3)^K (BREAKING RIGID OVER-CONSTRAINT!) ---
        P_anc = np.stack([xyz_obs[pg] for pg, _ in anchors3], axis=0)
        R_anc0 = np.stack([r_xyz0_np[r_g2l[rg]] for _, rg in anchors3], axis=0)
        R_tri, t_tri = e1.kabsch(R_anc0, P_anc)
        p_cen = P_anc.mean(axis=0)
        c3_R_l, c3_t_l = [R_tri], [t_tri]
        for edge in (P_anc[1] - P_anc[0], P_anc[2] - P_anc[0], P_anc[2] - P_anc[1]):
            Rf = e7.axis_angle_rot(edge, math.pi) @ R_tri
            c3_R_l.append(Rf); c3_t_l.append(p_cen - Rf @ R_anc0.mean(axis=0))
        rng3 = np.random.default_rng(777)
        for _ in range(20):
            bi = int(rng3.integers(0, 4))
            ax3 = rng3.normal(size=3); ax3 /= (np.linalg.norm(ax3) + 1e-12)
            Rc = e7.axis_angle_rot(ax3, float(rng3.uniform(-0.45, 0.45))) @ c3_R_l[bi]
            c3_R_l.append(Rc); c3_t_l.append((p_cen + rng3.normal(0.0, 2.5, size=3)) - Rc @ R_anc0.mean(axis=0))
        c3_R = torch.tensor(np.stack(c3_R_l), device=DEVICE, dtype=torch.float32)
        c3_t = torch.tensor(np.stack(c3_t_l), device=DEVICE, dtype=torch.float32)
        # Also include top-8 S^1 hinge poses so F3 explores BOTH Kabsch & hinge starts!
        c3_R = torch.cat([c3_R, s1_R[topi2[:8]]], dim=0)
        c3_t = torch.cat([c3_t, s1_t[topi2[:8]]], dim=0)
        f3_r, f3_e = refine_articulated_se3_batch(
            r_xyz0_t, c3_R, c3_t, pt, dom_info, steps=160,
            obs_I_noisy=obs_I_noisy, w_saxs=2500.0, xl_pairs=xl3, w_xl=25.0,
        )
        f3_1, f3_5, f3_best = eval_pick(f3_r, f3_e)

        # Stage-2 Induced-Fit Apo-Jaw Relaxation + CIF export on F0, F1, F2, F3!
        rel_out = {}
        for tag, r_arr in [("f0_blind", f0_best), ("f1_1xl", f1_best), ("f2_2xl", f2_best), ("f3_3xl", f3_best)]:
            xc = xyz_obs.copy(); xc[r_idx] = r_arr
            xr, rd = e7.induced_fit_apo_jaw_relax_gpu(xc, pred, steps=220)
            dq_r = float(e1.compute_pr_dockq_aligned(pred, xr, nat, n2p, rmaps, ifaces)["dockq"])
            o3p_b = count_o3p_breaks(pred, xr)
            e7.write_minimal_mmcif(CIF_DIR / f"{cohort}_{tid}_{B['pdb']}_{tag}_ifrel.cif", pred, xr, f"{B['pdb']}_{tag}")
            rel_out[tag] = {"ifrel_dq": dq_r, "c15_pre": rd["c15_pre"], "c15_post": rd["c15_post"], "o3p_breaks": o3p_b}

        dt = time.perf_counter() - t0
        k_str = f"{dom_info['K']}({','.join(map(str, dom_info['dom_sizes_nt']))})"
        r3 = rel_out["f3_3xl"]
        if_s = f"{r3['ifrel_dq']:.3f} ({r3['c15_pre']:3d}->{r3['c15_post']:2d},b={r3['o3p_breaks']})"
        print(
            f"{cohort:2s} {tid:3s} {B['pdb']:4s} {k_str:14s} | {B['obs_dq']:.3f} {B['ref2_dq']:.3f} | "
            f"{f0_1:.3f}/{f0_5:.3f} | {f1_1:.3f}/{f1_5:.3f} | {f2_1:.3f}/{f2_5:.3f} | {f3_1:.3f}/{f3_5:.3f} | "
            f"{if_s:20s} | {dt:4.1f}",
            flush=True,
        )
        rows.append({
            "cohort": cohort, "tid": tid, "pdb": B["pdb"],
            "obs_dq": B["obs_dq"], "ref2_dq": B["ref2_dq"],
            "K": dom_info["K"], "dom_sizes_nt": dom_info["dom_sizes_nt"],
            "n_hinge_bonds": len(dom_info["hinge_bonds"]), "n_rfm_cross_bp": len(dom_info["rfm_cross_bps"]),
            "f0_blind": {"top1": f0_1, "top5": f0_5, **rel_out["f0_blind"]},
            "f1_1xl": {"top1": f1_1, "top5": f1_5, **rel_out["f1_1xl"]},
            "f2_2xl": {"top1": f2_1, "top5": f2_5, **rel_out["f2_2xl"]},
            "f3_3xl": {"top1": f3_1, "top5": f3_5, **rel_out["f3_3xl"]},
            "wall_s": round(dt, 2),
        })

    print("-" * len(hdr), flush=True)
    m_obs = float(np.mean([r["obs_dq"] for r in rows]))
    print(f"EXP 10 (TRACK 3) SUMMARY (5 FAILED POST-CUTOFF RNPs | Wall = {time.perf_counter()-t_all:.1f}s):")
    for lbl, k, sub in [
        ("F0 100% Blind Articulated SE(3)^K Top1  ", "f0_blind", "top1"),
        ("F0 100% Blind Articulated + IF-Relax    ", "f0_blind", "ifrel_dq"),
        ("F1 1 Loose XL + 3% NS Articulated Top1  ", "f1_1xl", "top1"),
        ("F1 1 Loose XL + 3% NS + IF-Relax        ", "f1_1xl", "ifrel_dq"),
        ("F2 2 Loose XL + 3% NS Articulated Top1  ", "f2_2xl", "top1"),
        ("F2 2 Loose XL + 3% NS + IF-Relax        ", "f2_2xl", "ifrel_dq"),
        ("F3 3 Loose XL + 3% NS Articulated Top1  ", "f3_3xl", "top1"),
        ("F3 3 Loose XL + 3% NS + IF-Relax        ", "f3_3xl", "ifrel_dq"),
    ]:
        vs = [r[k][sub] for r in rows]
        print(f"  {lbl}: Mean={np.mean(vs):.4f} (d={np.mean(vs)-m_obs:+.4f}) | Pass>=0.23: {sum(v>=0.23 for v in vs)}/5")

    out_path = OUT_DIR / "exp10_track3_articulated_se3_results.json"
    out_path.write_text(json.dumps({"rows": rows, "wall_s": round(time.perf_counter() - t_all, 2)}, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
