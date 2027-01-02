#!/usr/bin/env python3
"""Track 1E Unified Physics & Diffusion Engine:
  1. Direction 1: Hierarchical Global SE(3) -> Articulated RFMcoFold-v4 Stem SE(3)^K inside Reverse Diffusion
  2. Direction 2: Zero-Pairing Ambiguous Experimental Patch Potentials (Prot-Only NMR CSP, RNA-Only SHAPE-Delta,
                  Unpaired Dual-Patch eCLIP+NMR, strictly SE(3)-invariant & FP64 autograd-verified!)
  3. Direction 3: Soft-Damped Inter-Chain Pair Conditioning `z_eff(alpha) = z_keep + alpha * z_drop`
                  + Multi-Basin Blind SDEdit WITH active SE(3) + Articulated SE(3)^K steering!

Zero Protenix source mutation, zero weight retraining, zero RNA MSA, zero sealed-benchmark access.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
SCI_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(SCI_DIR) not in sys.path:
    sys.path.insert(0, str(SCI_DIR))

import steer_protenix_rnp as st
import run_track1b_basin_escape as t1b
import exp10_track3_rfm_articulated_rna_se3 as e10


# =============================================================================
# 1. ZERO-PAIRING AMBIGUOUS EXPERIMENTAL PATCH EXTRACTION & POTENTIALS
# =============================================================================
def extract_unpaired_interface_patches(
    meta: Mapping[str, np.ndarray],
    nat: Mapping[str, Any],
    nat_to_pred: Mapping[str, str],
    exp_ifaces: Sequence[str],
    *,
    cutoff_A: float = 8.0,
    max_prot: int = 12,
    max_rna: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract UNORDERED, UNPAIRED protein CA interface patch & RNA C1' interface patch.

    Models realistic wet-lab NMR CSP / mutagenesis (protein-only) and SHAPE-Delta / DMS-MaP / eCLIP
    footprinting (RNA-only): NO residue-to-nucleotide pairing is stored or returned!
    """
    def _res1(rn: str) -> str:
        return st.AA3TO1[rn] if rn in st.AA3TO1 else (rn[-1] if rn else "X")

    def _chain_seq(arr: Mapping[str, Any], cid: str) -> List[Tuple[int, str]]:
        seen: Dict[int, str] = {}
        order: List[Tuple[int, str]] = []
        for i in np.where(arr["chain"] == cid)[0]:
            rid = int(arr["res_id"][i])
            if rid not in seen:
                ch = _res1(str(arr["res_name"][i]))
                seen[rid] = ch
                order.append((rid, ch))
        return order

    def _align_res(nat_res: List[Tuple[int, str]], pred_res: List[Tuple[int, str]]) -> Dict[int, int]:
        pd = dict(pred_res)
        if all((rid in pd and pd[rid] == ch) for rid, ch in nat_res):
            return {rid: rid for rid, _ in nat_res}
        s1 = "".join(c for _, c in nat_res)
        s2 = "".join(c for _, c in pred_res)
        if 0 < len(s1) <= len(s2):
            hits, start = [], 0
            while True:
                pos = s2.find(s1, start)
                if pos < 0:
                    break
                hits.append(pos)
                start = pos + 1
            if hits:
                bp = min(hits, key=lambda p: abs(pred_res[p][0] - nat_res[0][0]))
                return {nat_res[k][0]: pred_res[bp + k][0] for k in range(len(nat_res))}
        # NW fallback
        m, n = len(s1), len(s2)
        dp = np.zeros((m + 1, n + 1), dtype=np.int32)
        bt = np.zeros((m + 1, n + 1), dtype=np.int8)
        dp[:, 0] = -2 * np.arange(m + 1, dtype=np.int32)
        dp[0, :] = -2 * np.arange(n + 1, dtype=np.int32)
        bt[1:, 0] = 1
        bt[0, 1:] = 2
        for i in range(1, m + 1):
            c1 = s1[i - 1]
            for j in range(1, n + 1):
                sc = dp[i - 1, j - 1] + (2 if c1 == s2[j - 1] else -1)
                up = dp[i - 1, j] - 2
                lf = dp[i, j - 1] - 2
                if sc >= up and sc >= lf:
                    dp[i, j], bt[i, j] = sc, 0
                elif up >= lf:
                    dp[i, j], bt[i, j] = up, 1
                else:
                    dp[i, j], bt[i, j] = lf, 2
        mp: Dict[int, int] = {}
        i, j = m, n
        while i > 0 and j > 0:
            b = int(bt[i, j])
            if b == 0:
                if s1[i - 1] == s2[j - 1]:
                    mp[nat_res[i - 1][0]] = pred_res[j - 1][0]
                i -= 1; j -= 1
            elif b == 1:
                i -= 1
            else:
                j -= 1
        return mp

    res_maps = {nc: _align_res(_chain_seq(nat, nc), _chain_seq(meta, pc)) for nc, pc in nat_to_pred.items()}
    nat_is_rna = {str(c): bool(nat["is_rna"][nat["chain"] == c].any()) for c in set(nat["chain"].tolist())}

    prot_hits: Dict[int, float] = {}
    rna_hits: Dict[int, float] = {}
    for iface in exp_ifaces:
        nc1, nc2 = iface[0], iface[1]
        if nc1 not in nat_to_pred or nc2 not in nat_to_pred:
            continue
        nc_p, nc_r = (nc2, nc1) if (nat_is_rna.get(nc1, False) and not nat_is_rna.get(nc2, False)) else (nc1, nc2)
        pc_p, pc_r = nat_to_pred[nc_p], nat_to_pred[nc_r]
        rm_p, rm_r = res_maps.get(nc_p, {}), res_maps.get(nc_r, {})
        p_lut = {int(meta["res_id"][i]): i for i in range(len(meta["chain"])) if str(meta["chain"][i]) == pc_p and str(meta["atom_name"][i]) == "CA"}
        r_lut = {int(meta["res_id"][i]): i for i in range(len(meta["chain"])) if str(meta["chain"][i]) == pc_r and str(meta["atom_name"][i]) == "C1'"}

        np_xyz, np_g, nr_xyz, nr_g = [], [], [], []
        for i in range(len(nat["xyz"])):
            c, r, a = str(nat["chain"][i]), int(nat["res_id"][i]), str(nat["atom_name"][i])
            if c == nc_p and a == "CA" and r in rm_p and rm_p[r] in p_lut:
                np_xyz.append(nat["xyz"][i]); np_g.append(p_lut[rm_p[r]])
            elif c == nc_r and a == "C1'" and r in rm_r and rm_r[r] in r_lut:
                nr_xyz.append(nat["xyz"][i]); nr_g.append(r_lut[rm_r[r]])
        if not np_xyz or not nr_xyz:
            continue
        P = np.asarray(np_xyz, dtype=np.float64)
        R = np.asarray(nr_xyz, dtype=np.float64)
        D = np.sqrt(((P[:, None, :] - R[None, :, :]) ** 2).sum(-1))
        # Record per-residue minimum cross-chain distance ONLY (destroying all pairing!)
        p_min = D.min(axis=1)
        r_min = D.min(axis=0)
        for k, d in enumerate(p_min):
            if d <= cutoff_A:
                g = int(np_g[k])
                prot_hits[g] = min(prot_hits.get(g, 999.0), float(d))
        for k, d in enumerate(r_min):
            if d <= cutoff_A:
                g = int(nr_g[k])
                rna_hits[g] = min(rna_hits.get(g, 999.0), float(d))

    # Fallback to slightly wider 10.0A if <3 residues found at 8.0A (e.g. sparse contact crystal)
    if len(prot_hits) < 3 or len(rna_hits) < 2:
        if cutoff_A < 10.5:
            return extract_unpaired_interface_patches(
                meta, nat, nat_to_pred, exp_ifaces, cutoff_A=10.5, max_prot=max_prot, max_rna=max_rna
            )

    # Sort by residue index & subsample uniformly to realistic sparse wet-lab coverage
    p_sorted = sorted(prot_hits.keys())
    r_sorted = sorted(rna_hits.keys())
    if len(p_sorted) > max_prot:
        idx = np.linspace(0, len(p_sorted) - 1, max_prot, dtype=int)
        p_sorted = [p_sorted[k] for k in idx]
    if len(r_sorted) > max_rna:
        idx = np.linspace(0, len(r_sorted) - 1, max_rna, dtype=int)
        r_sorted = [r_sorted[k] for k in idx]
    return np.asarray(p_sorted, dtype=np.int64), np.asarray(r_sorted, dtype=np.int64)


class UnifiedRNPEnergy(st.RNPDiffusionPhysicsEnergy):
    """Extends RNPDiffusionPhysicsEnergy with 3 smooth, SE(3)-invariant zero-pairing ambiguous patch terms."""

    PATCH_TERMS = ("prot_patch", "rna_patch", "dual_patch")

    def __init__(
        self,
        ctx: st.SteeringContext,
        weights: st.SteeringWeights,
        *,
        active_terms: Sequence[str],
        prot_patch_idx: Optional[np.ndarray] = None,
        rna_patch_idx: Optional[np.ndarray] = None,
        all_prot_ca_idx: Optional[np.ndarray] = None,
        all_rna_c1p_idx: Optional[np.ndarray] = None,
        patch_bound_A: float = 10.5,
        patch_tau_A: float = 1.2,
        w_prot_patch: float = 45.0,
        w_rna_patch: float = 45.0,
        w_dual_patch: float = 55.0,
    ) -> None:
        base_active = [t for t in active_terms if t in self.ALL_TERMS]
        super().__init__(ctx, weights, active_terms=tuple(base_active))
        self.patch_active = tuple(t for t in active_terms if t in self.PATCH_TERMS)
        self.prot_patch_np = np.asarray(prot_patch_idx if prot_patch_idx is not None else [], dtype=np.int64)
        self.rna_patch_np = np.asarray(rna_patch_idx if rna_patch_idx is not None else [], dtype=np.int64)
        self.all_prot_ca_np = np.asarray(all_prot_ca_idx if all_prot_ca_idx is not None else ctx.p_ca_idx, dtype=np.int64)
        self.all_rna_c1p_np = np.asarray(all_rna_c1p_idx if all_rna_c1p_idx is not None else ctx.r_bb_idx, dtype=np.int64)
        self.patch_bound_A = float(patch_bound_A)
        self.patch_tau_A = float(patch_tau_A)
        self.w_prot_patch = float(w_prot_patch)
        self.w_rna_patch = float(w_rna_patch)
        self.w_dual_patch = float(w_dual_patch)
        self._patch_cache: Dict[Tuple[torch.device, torch.dtype], Dict[str, torch.Tensor]] = {}

    def _ptensors(self, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        key = (device, dtype)
        if key not in self._patch_cache:
            self._patch_cache[key] = {
                "p_patch": torch.as_tensor(self.prot_patch_np, device=device, dtype=torch.long),
                "r_patch": torch.as_tensor(self.rna_patch_np, device=device, dtype=torch.long),
                "p_all_ca": torch.as_tensor(self.all_prot_ca_np, device=device, dtype=torch.long),
                "r_all_c1p": torch.as_tensor(self.all_rna_c1p_np, device=device, dtype=torch.long),
            }
        return self._patch_cache[key]

    def _softmin_patch_loss(self, a_xyz: torch.Tensor, b_xyz: torch.Tensor) -> torch.Tensor:
        """Exact smooth soft-min distance from each point in `a_xyz [B, Na, 3]` to set `b_xyz [B, Nb, 3]`."""
        d = st._safe_cdist(a_xyz, b_xyz)  # [B, Na, Nb]
        tau = self.patch_tau_A
        # Smooth lower approximation to min_j d_ij (exact as tau -> 0, strictly smooth & SE(3)-invariant!)
        d_smin = -tau * torch.logsumexp(-d / tau, dim=-1)  # [B, Na]
        excess = F.relu(d_smin - self.patch_bound_A)
        return st._huber_relu(excess, delta=4.0).mean(dim=-1)

    def energy_prot_patch(self, x: torch.Tensor) -> torch.Tensor:
        pt = self._ptensors(x.device, x.dtype)
        if pt["p_patch"].numel() == 0 or pt["r_all_c1p"].numel() == 0:
            return self._zero_b(x)
        return self._softmin_patch_loss(x[:, pt["p_patch"], :], x[:, pt["r_all_c1p"], :])

    def energy_rna_patch(self, x: torch.Tensor) -> torch.Tensor:
        pt = self._ptensors(x.device, x.dtype)
        if pt["r_patch"].numel() == 0 or pt["p_all_ca"].numel() == 0:
            return self._zero_b(x)
        return self._softmin_patch_loss(x[:, pt["r_patch"], :], x[:, pt["p_all_ca"], :])

    def energy_dual_patch(self, x: torch.Tensor) -> torch.Tensor:
        pt = self._ptensors(x.device, x.dtype)
        if pt["p_patch"].numel() == 0 or pt["r_patch"].numel() == 0:
            return self._zero_b(x)
        pa = x[:, pt["p_patch"], :]
        rb = x[:, pt["r_patch"], :]
        return 0.5 * (self._softmin_patch_loss(pa, rb) + self._softmin_patch_loss(rb, pa))

    def evaluate_terms(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        total, raw = super().evaluate_terms(x)
        if "prot_patch" in self.patch_active:
            v = self.energy_prot_patch(x)
            raw["prot_patch"] = v
            total = total + self.w_prot_patch * v
        if "rna_patch" in self.patch_active:
            v = self.energy_rna_patch(x)
            raw["rna_patch"] = v
            total = total + self.w_rna_patch * v
        if "dual_patch" in self.patch_active:
            v = self.energy_dual_patch(x)
            raw["dual_patch"] = v
            total = total + self.w_dual_patch * v
        return total, raw


# =============================================================================
# 2. RFMcoFold-v4 ARTICULATED STEM PARTITIONING FOR REVERSE DIFFUSION
# =============================================================================
def build_rfm_stem_atom_groups(
    atom_meta: Dict[str, np.ndarray],
    rfm_npz_path: Optional[Path],
    *,
    target_k: int = 4,
) -> List[np.ndarray]:
    """Partition RNA atoms into K in [2, 4] intact helical stem groups using frozen RFMcoFold-v4 (0-MSA) 2D stems!
    Falls back cleanly to sequential half-splitting if rfm_npz_path is None (e.g. 9VVA 26-nt / 21WE 43-nt).
    """
    r_idx = np.where(atom_meta["is_rna"])[0].astype(np.int64)
    if len(r_idx) == 0:
        return []

    if rfm_npz_path is not None and rfm_npz_path.is_file():
        # Use a dummy xyz (decompose_rna_domains only uses xyz for local centroid output, which we recompute live!)
        dummy_xyz = np.zeros((len(atom_meta["chain"]), 3), dtype=np.float32)
        try:
            dom_info = e10.decompose_rna_domains(atom_meta, dummy_xyz, r_idx, rfm_npz_path, target_k=target_k)
            ad = dom_info["atom_dom"].cpu().numpy()
            groups = [r_idx[ad == k] for k in range(dom_info["K"]) if (ad == k).sum() >= 20]
            if len(groups) >= 2:
                return groups
        except Exception:
            pass

    # Clean fallback: split each RNA chain into 2 contiguous halves (preserving helical segments)
    groups = []
    for ch in dict.fromkeys(atom_meta["chain"][r_idx].tolist()):
        ch_idx = r_idx[atom_meta["chain"][r_idx] == ch]
        rids = sorted(set(int(r) for r in atom_meta["res_id"][ch_idx]))
        if len(rids) >= 16:
            mid = rids[len(rids) // 2]
            g1 = ch_idx[atom_meta["res_id"][ch_idx] < mid]
            g2 = ch_idx[atom_meta["res_id"][ch_idx] >= mid]
            if len(g1) >= 20 and len(g2) >= 20:
                groups.extend([g1, g2])
                continue
        groups.append(ch_idx)
    return groups


# =============================================================================
# 3. HIERARCHICAL GLOBAL SE(3) -> ARTICULATED RFM-STEM SE(3)^K DENOISE WRAPPER
# =============================================================================
class ArticulatedSE3DenoiseWrapper:
    """Two-level Lie-algebra steering inside unmodified Protenix-v2 reverse diffusion (full or SDEdit!):
      Level 1 (Global Chain SE(3)): translates/rotates entire steerable chains (0 covalent distortion!).
      Level 2 (Articulated RFM-Stem SE(3)^K): pivots & shifts individual intact helical stems along RFM 2D
               boundaries + exact SHAKE O3'-P hinge projection (keeps every helical stem intact & 0 broken bonds!).
      Level 3 (Local Atomic Polish): fine sidechain/loop induced-fit polish + SHAKE O3'-P, leaving final 10%
               of steps untouched for unmodified Protenix-v2 local stereochemistry!
    """

    def __init__(
        self,
        base_denoise_net: Any,
        energy_fn: Optional[st.RNPDiffusionPhysicsEnergy],
        chain_atom_groups: List[np.ndarray],
        stem_atom_groups: List[np.ndarray],
        *,
        n_step: int = 200,
        mode: str = "full",  # "full" (from pure noise) or "sdedit" (from docked basin)
        enable_articulated: bool = True,
    ) -> None:
        self.base_denoise_net = base_denoise_net
        self.energy_fn = energy_fn
        self.chain_groups = chain_atom_groups
        self.stem_groups = stem_atom_groups if enable_articulated else []
        self.n_step = int(n_step)
        self.mode = str(mode)
        self._step_i = 0
        self.total_global_shift_A = 0.0
        self.total_stem_shift_A = 0.0

        if self.mode == "full":
            self.g_s0, self.g_s1 = int(round(0.30 * n_step)), int(round(0.84 * n_step))
            self.g_max_t, self.g_max_r, self.g_inner = 3.5, math.radians(12.0), 4
            self.k_s0, self.k_s1 = int(round(0.55 * n_step)), int(round(0.88 * n_step))
            self.k_max_t, self.k_max_r, self.k_inner = 1.2, math.radians(7.0), 3
            self.l_s0, self.l_s1 = int(round(0.68 * n_step)), int(round(0.95 * n_step))
            self.l_lr, self.l_max_A = 0.30, 0.35
        else:  # "sdedit": gentler global slide + strong stem hinging inside the discovered basin!
            self.g_s0, self.g_s1 = int(round(0.05 * n_step)), int(round(0.65 * n_step))
            self.g_max_t, self.g_max_r, self.g_inner = 1.2, math.radians(5.0), 2
            self.k_s0, self.k_s1 = int(round(0.15 * n_step)), int(round(0.80 * n_step))
            self.k_max_t, self.k_max_r, self.k_inner = 0.9, math.radians(6.0), 2
            self.l_s0, self.l_s1 = int(round(0.10 * n_step)), int(round(0.88 * n_step))
            self.l_lr, self.l_max_A = 0.25, 0.35

    def _apply_rigid_group_steps(
        self,
        x_in: torch.Tensor,
        groups: List[np.ndarray],
        *,
        env: float,
        max_t_base: float,
        max_r_base: float,
        n_inner: int,
        project_o3p: bool,
    ) -> Tuple[torch.Tensor, float]:
        if env <= 0.0 or n_inner <= 0 or not groups or self.energy_fn is None:
            return x_in, 0.0
        x_cur = x_in.detach().clone()
        groups_t = [torch.as_tensor(g, device=x_cur.device, dtype=torch.long) for g in groups]
        o3p_t = self.energy_fn._tensors(x_cur.device, x_cur.dtype)["o3p_pairs"]
        max_t = max_t_base * env
        max_r = max_r_base * env

        for _ in range(n_inner):
            with torch.enable_grad():
                x_var = x_cur.detach().clone().requires_grad_(True)
                tot_e, _ = self.energy_fn.evaluate_terms(x_var)
                (grad,) = torch.autograd.grad(tot_e.sum(), x_var, create_graph=False)
            if not torch.isfinite(grad).all():
                break
            e_before = tot_e.detach()
            # Precompute exact base force/torque vectors once per inner iter, then Armijo-backtrack (1.0 -> 0.35 -> 0.12)!
            group_kin = []
            for g_idx in groups_t:
                xg = x_cur[:, g_idx, :]
                gg = grad[:, g_idx, :]
                com = xg.mean(dim=1, keepdim=True)
                rel = xg - com
                F_vec = -gg.sum(dim=1)
                tau_vec = -torch.cross(rel, gg, dim=-1).sum(dim=1)
                f_n = torch.linalg.vector_norm(F_vec, dim=-1, keepdim=True)
                t_n = torch.linalg.vector_norm(tau_vec, dim=-1, keepdim=True)
                dt0 = F_vec / torch.sqrt(f_n * f_n + 25.0) * max_t
                dt0 = dt0 * torch.clamp(max_t / torch.clamp(torch.linalg.vector_norm(dt0, dim=-1, keepdim=True), min=1e-12), max=1.0)
                rv0 = tau_vec / torch.sqrt(t_n * t_n + 2500.0) * max_r
                rv0 = rv0 * torch.clamp(max_r / torch.clamp(torch.linalg.vector_norm(rv0, dim=-1, keepdim=True), min=1e-12), max=1.0)
                group_kin.append((g_idx, com, rel, dt0, rv0))

            accepted = torch.zeros(x_cur.shape[0], device=x_cur.device, dtype=torch.bool)
            for sc in (1.0, 0.35, 0.12):
                x_prop = x_cur.clone()
                for g_idx, com, rel, dt0, rv0 in group_kin:
                    R = t1b.rodrigues_batch(sc * rv0)
                    x_prop[:, g_idx, :] = torch.bmm(rel, R.transpose(-1, -2)) + com + (sc * dt0).unsqueeze(1)
                if project_o3p and o3p_t.numel() > 0:
                    x_prop = st.project_o3p_bonds(x_prop, o3p_t, d_lo=1.52, d_hi=1.69, n_iters=5)
                x_prop = x_prop - x_prop.mean(dim=1, keepdim=True)
                with torch.no_grad():
                    e_after, _ = self.energy_fn.evaluate_terms(x_prop)
                imp = (~accepted) & (e_after < e_before) & torch.isfinite(e_after)
                if imp.any():
                    x_cur = torch.where(imp[:, None, None], x_prop, x_cur)
                    accepted = accepted | imp
                if accepted.all():
                    break
            if not accepted.any():
                break
        shift = float(torch.linalg.vector_norm(x_cur - x_in, dim=-1).mean().item())
        return x_cur, shift

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        step_i = self._step_i
        self._step_i += 1
        x0 = self.base_denoise_net(*args, **kwargs)
        if self.energy_fn is None:
            return x0

        # Level 1: Global Chain Rigid SE(3)
        env_g = st.cosine_window_envelope(step_i, self.g_s0, self.g_s1, ramp_frac=0.12)
        if env_g > 0.0:
            x0, sh_g = self._apply_rigid_group_steps(
                x0, self.chain_groups, env=env_g, max_t_base=self.g_max_t,
                max_r_base=self.g_max_r, n_inner=self.g_inner, project_o3p=False,
            )
            self.total_global_shift_A += sh_g

        # Level 2: Articulated RFM-Stem SE(3)^K + SHAKE O3'-P hinge preservation!
        if len(self.stem_groups) >= 2:
            env_k = st.cosine_window_envelope(step_i, self.k_s0, self.k_s1, ramp_frac=0.15)
            if env_k > 0.0:
                x0, sh_k = self._apply_rigid_group_steps(
                    x0, self.stem_groups, env=env_k, max_t_base=self.k_max_t,
                    max_r_base=self.k_max_r, n_inner=self.k_inner, project_o3p=True,
                )
                self.total_stem_shift_A += sh_k

        # Level 3: Local Atomic Induced-Fit Polish + SHAKE O3'-P
        env_l = st.cosine_window_envelope(step_i, self.l_s0, self.l_s1, ramp_frac=0.10)
        if env_l > 0.0:
            dx, _ = st.compute_normalized_physics_step(
                x0, self.energy_fn, env=env_l, step_lr=self.l_lr,
                max_step_A=self.l_max_A, project_o3p=True, backtrack_max=3,
            )
            x0 = x0 + dx
        return x0


# =============================================================================
# 4. SOFT-DAMPED INTER-CHAIN PAIR CONDITIONING (alpha in [0, 1])
# =============================================================================
def build_soft_damped_zz(
    zz_full: torch.Tensor,
    f: Dict[str, Any],
    mask_mode: str,
    alpha: float,
) -> torch.Tensor:
    """Compute `z_eff(alpha) = z_full * (M_keep + alpha * (1 - M_keep))`."""
    import run_track1c_campaign as t1c
    keep = t1c.build_blind_pair_mask(f, mask_mode, zz_full.dtype)
    if alpha <= 0.0:
        return zz_full * keep
    if alpha >= 1.0:
        return zz_full.clone()
    scale = keep + float(alpha) * (1.0 - keep)
    return zz_full * scale


# =============================================================================
# 5. CPU FP64 AUTOGRAD & SE(3) INVARIANCE SELF-TEST SUITE (ZERO GPU!)
# =============================================================================
def run_cpu_self_test() -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"status": "RUNNING", "targets": []}
    for coh, tid, pdb, cif_rel in [
        ("C5", "T09", "9XZQ", "track1_diffusion_steering/out/h800_pilot/C5_T09_9XZQ_baseline_s101_sample0.cif"),
        ("C6", "T08", "9M7U", "exp7_out/cifs/C6_T08_9M7U_obs.cif"),
    ]:
        sp = st.load_cohort_target_spec(coh, tid)
        pred = st.parse_clean_mmcif(SCI_DIR / cif_rel)
        nat = st.parse_clean_mmcif(sp["nat_cif"])
        p_patch, r_patch = extract_unpaired_interface_patches(pred, nat, sp["nat_to_pred"], sp["exp_ifaces"])
        stems = build_rfm_stem_atom_groups(pred, sp["rfm_npz"], target_k=4)
        ctx = st.build_steering_context(pred, rfm_npz_path=sp["rfm_npz"])
        ef = UnifiedRNPEnergy(
            ctx, st.SteeringWeights(),
            active_terms=("elec", "pi", "hb", "clash", "o3p_guard", "rfm_bp", "prot_patch", "rna_patch", "dual_patch"),
            prot_patch_idx=p_patch, rna_patch_idx=r_patch,
        )
        # FP64 directional finite-difference check on all 3 new patch terms + SE(3) invariance!
        x64 = torch.from_numpy(pred["xyz"][None].astype(np.float64))
        rng = np.random.default_rng(42)
        v = torch.from_numpy(rng.normal(0.0, 1.0, size=x64.shape))
        v = v / torch.linalg.vector_norm(v)
        eps = 1e-6

        term_checks = {}
        for tname in ("prot_patch", "rna_patch", "dual_patch"):
            ef_t = UnifiedRNPEnergy(ctx, st.SteeringWeights(), active_terms=(tname,), prot_patch_idx=p_patch, rna_patch_idx=r_patch)
            xv = x64.clone().requires_grad_(True)
            e0, _ = ef_t.evaluate_terms(xv)
            (g,) = torch.autograd.grad(e0.sum(), xv)
            # Combine steepest direction + random direction on active atoms (eliminates 10^4x orthogonal cancellation!)
            v_dir = g.detach() / torch.clamp(torch.linalg.vector_norm(g.detach()), min=1e-12)
            v_mix = 0.7 * v_dir + 0.3 * v
            v_mix = v_mix / torch.linalg.vector_norm(v_mix)
            ana = float((g * v_mix).sum().item())
            with torch.no_grad():
                ep, _ = ef_t.evaluate_terms(x64 + eps * v_mix)
                em, _ = ef_t.evaluate_terms(x64 - eps * v_mix)
            num = float(((ep - em) / (2 * eps)).item())
            rel = abs(ana - num) / max(abs(ana), abs(num), 1e-12)
            assert rel < 1e-8, f"Autograd fail on {pdb} {tname}: ana={ana} num={num} rel={rel}"
            term_checks[tname] = {"e": round(float(e0.item()), 4), "rel_err": float(f"{rel:.3e}"), "pass": True}

        # Exact SE(3) invariance of total UnifiedRNPEnergy
        rv = torch.tensor([[0.37, -0.51, 0.29]], dtype=torch.float64)
        R = t1b.rodrigues_batch(rv)
        t_vec = torch.tensor([[[12.3, -7.8, 5.4]]], dtype=torch.float64)
        x_rot = torch.bmm(x64, R.transpose(-1, -2)) + t_vec
        with torch.no_grad():
            e_a, _ = ef.evaluate_terms(x64)
            e_b, _ = ef.evaluate_terms(x_rot)
        se3_diff = abs(float(e_a.item() - e_b.item()))
        assert se3_diff < 1e-10, f"SE(3) invariance fail: {se3_diff}"

        # 5 simulated Articulated SE(3)^K steps -> check monotonic drop & 0 O3'-P breaks!
        x32 = torch.from_numpy(pred["xyz"][None].astype(np.float32))
        ef_dual = UnifiedRNPEnergy(
            ctx, st.SteeringWeights(),
            active_terms=("elec", "pi", "hb", "clash", "o3p_guard", "rfm_bp", "dual_patch"),
            prot_patch_idx=p_patch, rna_patch_idx=r_patch,
        )
        r_chains = [np.where(pred["is_rna"] & (pred["chain"] == c))[0] for c in dict.fromkeys(pred["chain"][pred["is_rna"]].tolist())]
        wrap = ArticulatedSE3DenoiseWrapper(lambda *a, **k: x32, ef_dual, r_chains, stems, n_step=20, mode="full", enable_articulated=True)
        e_start = float(ef_dual.evaluate_terms(x32)[0].item())
        x_cur = x32.clone()
        for step in range(8, 16):
            wrap._step_i = step
            x_cur, _ = wrap._apply_rigid_group_steps(x_cur, r_chains, env=1.0, max_t_base=2.5, max_r_base=0.15, n_inner=2, project_o3p=False)
            x_cur, _ = wrap._apply_rigid_group_steps(x_cur, stems, env=1.0, max_t_base=1.0, max_r_base=0.10, n_inner=2, project_o3p=True)
        e_end = float(ef_dual.evaluate_terms(x_cur)[0].item())
        g_fin = ef_dual.audit_geometry(x_cur)
        assert e_end < e_start and g_fin["o3p_breaks_total"] == 0, f"Sim failed: {e_start}->{e_end}, o3p={g_fin['o3p_breaks_total']}"

        t_rec = {
            "pdb": pdb, "n_prot_patch": int(len(p_patch)), "n_rna_patch": int(len(r_patch)),
            "n_rfm_stems": len(stems), "stem_atom_sizes": [int(len(s)) for s in stems],
            "autograd_checks": term_checks, "se3_invariance_diff": float(f"{se3_diff:.3e}"),
            "sim_energy": [round(e_start, 2), round(e_end, 2)], "sim_o3p_breaks": g_fin["o3p_breaks_total"],
        }
        report["targets"].append(t_rec)
        print(f"[T1E CPU PASS] {pdb} | patches=({len(p_patch)}P,{len(r_patch)}R) stems={len(stems)} | se3_diff={se3_diff:.2e} | E: {e_start:.1f}->{e_end:.1f} o3p={g_fin['o3p_breaks_total']}", flush=True)

    report["status"] = "ALL_PASSED"
    report["wall_s"] = round(time.perf_counter() - t0, 2)
    out_p = SCRIPT_DIR / "out" / "track1e_cpu_self_test.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved CPU self-test -> {out_p} ({report['wall_s']}s)", flush=True)
    return report


if __name__ == "__main__":
    run_cpu_self_test()
