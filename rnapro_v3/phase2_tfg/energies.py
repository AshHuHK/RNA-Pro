"""Task C (§17): Phase 2 Differentiable TFG Energy Kernels & Experimental Constraint Interfaces.

All energy terms operate purely on PyTorch tensors `x: [B, A, 3]` (FP32/FP64), are fully
differentiable (verified by finite-difference `torch.autograd.gradcheck`), and require
ZERO modifications to `Protenix_v3` source code.

Included Kernels:
  1. `ClashEnergy` (`E_clash`) — smooth `<2.05 A` non-adjacent steric repulsion targeting `clash_R <= 0.005`.
  2. `O3PEnergy` (`E_o3p`) — flat-bottom covalent `O3'-P` bond-length protection `[1.52, 1.69] A`.
  3. `RFMv3Pair2DEnergy` (`E_rfm2d`) — zero-MSA `RFMcoFold-v3` (`v3_train_full`) soft 2D base-pair
     `C1'-C1'` (`[9.2, 11.8] A`) + nucleobase heavy-atom H-bond (`<= 3.5 A`) potential.
  4. `NMRDistEnergy` (`E_nmr_dist`) — pluggable NOE upper/lower bound flat-bottom distance restraints.
  5. `SAXSRgEnergy` (`E_saxs_rg`) — pluggable SAXS radius-of-gyration (`Rg`) restraint.
  6. `CryoEMMapEnergy` (`E_cryoem_map`) — differentiable 3D Gaussian density map correlation loss (`1 - CC`).
  7. `ReactivityHintEnergy` (`E_reactivity_hint`) — differentiable SHAPE/DMS 1D probing unpairedness potential.
  8. `MultiConformerRepulsionEnergy` (`E_repel_multi`) — SE(3)-invariant inter-sample `C1'` distance-matrix
     repulsion for clash-free multi-conformer generation & distillation.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

WC_PAIRS = frozenset({("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")})


def _huber_relu(excess: torch.Tensor, delta: float = 4.0) -> torch.Tensor:
    """Smooth quadratic-to-linear penalty on positive excess `relu(v)` (prevents gradient explosion)."""
    pos = F.relu(excess)
    return torch.where(pos <= delta, 0.5 * pos * pos, delta * (pos - 0.5 * delta))


class TFGEnergyTerm(ABC):
    """Unified base interface for all Phase 2 physical, prior, experimental, and diversity potentials."""

    name: str = "base"

    @abstractmethod
    def energy(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-sample energy `[B]` (or scalar summed over batch) differentiable w.r.t. `x [B, A, 3]`."""
        raise NotImplementedError


class ClashEnergy(TFGEnergyTerm):
    """Differentiable `<d_cut` non-adjacent steric clash repulsion (`d_cut = 2.05 A` clears `<2.0 A` cleanly)."""

    name = "E_clash"

    def __init__(
        self,
        atom_to_token: np.ndarray,
        atom_chain: np.ndarray,
        *,
        d_cut: float = 2.05,
        eps: float = 1e-6,
    ) -> None:
        self.d_cut = float(d_cut)
        self.eps = float(eps)
        a2t = np.asarray(atom_to_token, dtype=np.int64)
        chs = np.asarray(atom_chain, dtype=np.int64)
        A = len(a2t)
        # Precompute strict upper-triangular non-adjacent mask for fast GPU evaluation (A <= 4096)
        if A <= 4096:
            non_adj = (chs[:, None] != chs[None, :]) | (np.abs(a2t[:, None] - a2t[None, :]) > 1)
            upper = np.triu(np.ones((A, A), dtype=bool), k=1)
            self._non_adj_upper_np: Optional[np.ndarray] = non_adj & upper
        else:
            self._non_adj_upper_np = None
        self._a2t_np = a2t
        self._chs_np = chs
        self._mask_cache: Dict[Tuple[str, int], torch.Tensor] = {}

    def _get_mask(self, device: torch.device) -> torch.Tensor:
        key = (str(device), len(self._a2t_np))
        if key not in self._mask_cache:
            assert self._non_adj_upper_np is not None, "Large-A (>4096) chunked clash path not needed for L<=512 proto"
            self._mask_cache[key] = torch.from_numpy(self._non_adj_upper_np).to(device=device)
        return self._mask_cache[key]

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, A, 3]
        B, A, _ = x.shape
        mask = self._get_mask(x.device)
        # Pre-filter active close pairs under no_grad so autograd only differentiates actual clashes!
        out = []
        for b in range(B):
            xb = x[b]
            with torch.no_grad():
                d_est = torch.cdist(xb, xb)
                active = mask & (d_est < (self.d_cut + 0.15))
                idx = torch.nonzero(active, as_tuple=False)
            if idx.numel() == 0:
                out.append(xb.sum() * 0.0)
            else:
                diff = xb[idx[:, 0]] - xb[idx[:, 1]]
                dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + self.eps)
                pen = F.relu(self.d_cut - dist)
                # Extensive physical Hookean steric potential: per-pair force = (d_cut - d), independent of molecule size A!
                out.append(0.5 * torch.sum(pen * pen))
        return torch.stack(out, dim=0)


class O3PEnergy(TFGEnergyTerm):
    """Differentiable flat-bottom covalent `O3'-P` bond-length protection (`[1.52, 1.69] A`)."""

    name = "E_o3p"

    def __init__(
        self,
        o3p_pairs: np.ndarray,
        *,
        d_lo: float = 1.52,
        d_hi: float = 1.69,
        huber_delta: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        arr = np.asarray(o3p_pairs, dtype=np.int64).reshape(-1, 2)
        self._pairs_np = arr
        self.d_lo = float(d_lo)
        self.d_hi = float(d_hi)
        self.huber_delta = float(huber_delta)
        self.eps = float(eps)
        self._cache: Dict[str, torch.Tensor] = {}

    def _get_pairs(self, device: torch.device) -> torch.Tensor:
        k = str(device)
        if k not in self._cache:
            self._cache[k] = torch.from_numpy(self._pairs_np).to(device=device)
        return self._cache[k]

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        pairs = self._get_pairs(x.device)
        if len(pairs) == 0:
            return x.sum(dim=(-1, -2)) * 0.0
        diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + self.eps)
        e_hi = _huber_relu(dist - self.d_hi, delta=self.huber_delta)
        e_lo = _huber_relu(self.d_lo - dist, delta=self.huber_delta)
        # Extensive covalent spring potential: each stretched/compressed O3'-P bond gets O(1) restoring force!
        return torch.sum(e_hi + e_lo, dim=-1)


class RFMv3Pair2DEnergy(TFGEnergyTerm):
    """Differentiable zero-MSA `RFMcoFold-v3` (`v3_train_full`) 2D base-pair contact potential.

    Combines flat-bottom `C1'-C1'` distance attraction (`[9.2, 11.8] A`) and optional smooth
    nucleobase heavy-atom H-bond proximity (`<= 3.5 A`) on pairs with `p_rfm >= p_min`.
    """

    name = "E_rfm2d"

    def __init__(
        self,
        c1_pairs: np.ndarray,
        pair_weights: np.ndarray,
        *,
        base_atom_pairs: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
        c1_lo: float = 9.2,
        c1_hi: float = 11.8,
        hb_hi: float = 3.5,
        hb_weight: float = 0.35,
        hb_softmin_beta: float = 4.0,
        huber_delta: float = 4.0,
        eps: float = 1e-8,
    ) -> None:
        self._pairs_np = np.asarray(c1_pairs, dtype=np.int64).reshape(-1, 2)
        self._w_np = np.asarray(pair_weights, dtype=np.float32).reshape(-1)
        assert len(self._pairs_np) == len(self._w_np)
        self.base_atom_pairs = base_atom_pairs
        self.c1_lo = float(c1_lo)
        self.c1_hi = float(c1_hi)
        self.hb_hi = float(hb_hi)
        self.hb_weight = float(hb_weight)
        self.hb_softmin_beta = float(hb_softmin_beta)
        self.huber_delta = float(huber_delta)
        self.eps = float(eps)
        self._cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._hb_cache: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float]]] = {}

    @classmethod
    def from_rfm_prob_matrix(
        cls,
        p_rfm: np.ndarray,
        v_rfm: np.ndarray,
        c1p_atom_idx: np.ndarray,
        *,
        base_heavy_atoms: Optional[Sequence[np.ndarray]] = None,
        p_min: float = 0.50,
        **kwargs: Any,
    ) -> "RFMv3Pair2DEnergy":
        L = p_rfm.shape[0]
        iu, ju = np.triu_indices(L, k=1)
        keep = (v_rfm[iu, ju] > 0.5) & (p_rfm[iu, ju] >= float(p_min))
        ii, jj = iu[keep], ju[keep]
        c1_pairs = []
        weights = []
        base_pairs = [] if base_heavy_atoms is not None else None
        for a, b in zip(ii, jj):
            ca, cb = int(c1p_atom_idx[a]), int(c1p_atom_idx[b])
            if ca < 0 or cb < 0:
                continue
            c1_pairs.append((ca, cb))
            weights.append(float(p_rfm[a, b]))
            if base_pairs is not None and base_heavy_atoms is not None:
                base_pairs.append((base_heavy_atoms[a], base_heavy_atoms[b]))
        arr = np.asarray(c1_pairs, dtype=np.int64).reshape(-1, 2) if c1_pairs else np.zeros((0, 2), dtype=np.int64)
        w = np.asarray(weights, dtype=np.float32) if weights else np.zeros(0, dtype=np.float32)
        return cls(arr, w, base_atom_pairs=base_pairs, **kwargs)

    def _get_tensors(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        k = f"{device}:{dtype}"
        if k not in self._cache:
            self._cache[k] = (
                torch.from_numpy(self._pairs_np).to(device=device),
                torch.from_numpy(self._w_np).to(device=device, dtype=dtype),
            )
        return self._cache[k]

    def _get_hb(self, device: torch.device) -> List[Tuple[torch.Tensor, torch.Tensor, float]]:
        k = str(device)
        if k not in self._hb_cache:
            items: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
            if self.base_atom_pairs is not None:
                for (ba, bb), w in zip(self.base_atom_pairs, self._w_np):
                    if len(ba) > 0 and len(bb) > 0:
                        items.append((
                            torch.from_numpy(np.asarray(ba, dtype=np.int64)).to(device=device),
                            torch.from_numpy(np.asarray(bb, dtype=np.int64)).to(device=device),
                            float(w),
                        ))
            self._hb_cache[k] = items
        return self._hb_cache[k]

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        pairs, w = self._get_tensors(x.device, x.dtype)
        if len(pairs) == 0:
            return x.sum(dim=(-1, -2)) * 0.0
        diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + self.eps)
        e_c1 = _huber_relu(dist - self.c1_hi, delta=self.huber_delta) + _huber_relu(self.c1_lo - dist, delta=self.huber_delta)
        # Extensive pair-level potential (each violated base pair gets O(1) force, safely bounded by per-atom clip)
        total = torch.sum(e_c1 * w[None, :], dim=-1)

        if self.base_atom_pairs is not None and self.hb_weight > 0.0:
            hb_items = self._get_hb(x.device)
            if hb_items:
                hb_acc = x.sum(dim=(-1, -2)) * 0.0
                beta = self.hb_softmin_beta
                for ta, tb, wv in hb_items:
                    pa = x[:, ta, :]  # [B, Na, 3]
                    pb = x[:, tb, :]  # [B, Nb, 3]
                    dmat = torch.sqrt(torch.sum((pa[:, :, None, :] - pb[:, None, :, :]) ** 2, dim=-1) + self.eps)
                    flat = dmat.reshape(x.shape[0], -1)
                    # Smooth soft-minimum distance across base heavy atom pairs
                    d_soft = -(1.0 / beta) * torch.logsumexp(-beta * flat, dim=-1)
                    hb_acc = hb_acc + wv * _huber_relu(d_soft - self.hb_hi, delta=self.huber_delta)
                total = total + self.hb_weight * hb_acc
        return total


class NMRDistEnergy(TFGEnergyTerm):
    """Pluggable experimental NMR-NOE flat-bottom distance restraint potential `[d_lo, d_hi]`."""

    name = "E_nmr_dist"

    def __init__(
        self,
        atom_pairs: np.ndarray,
        d_lo: np.ndarray,
        d_hi: np.ndarray,
        weights: Optional[np.ndarray] = None,
        *,
        huber_delta: float = 3.0,
        eps: float = 1e-8,
    ) -> None:
        self._pairs = np.asarray(atom_pairs, dtype=np.int64).reshape(-1, 2)
        self._d_lo = np.asarray(d_lo, dtype=np.float64).reshape(-1)
        self._d_hi = np.asarray(d_hi, dtype=np.float64).reshape(-1)
        self._w = np.ones(len(self._pairs), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
        assert len(self._pairs) == len(self._d_lo) == len(self._d_hi) == len(self._w)
        self.huber_delta = float(huber_delta)
        self.eps = float(eps)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        if len(self._pairs) == 0:
            return x.sum(dim=(-1, -2)) * 0.0
        pairs = torch.from_numpy(self._pairs).to(device=x.device)
        lo = torch.from_numpy(self._d_lo).to(device=x.device, dtype=x.dtype)
        hi = torch.from_numpy(self._d_hi).to(device=x.device, dtype=x.dtype)
        w = torch.from_numpy(self._w).to(device=x.device, dtype=x.dtype)
        diff = x[:, pairs[:, 0], :] - x[:, pairs[:, 1], :]
        dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + self.eps)
        pen = _huber_relu(dist - hi[None, :], delta=self.huber_delta) + _huber_relu(lo[None, :] - dist, delta=self.huber_delta)
        return torch.sum(pen * w[None, :], dim=-1) / torch.clamp(w.sum(), min=1e-6)


class SAXSRgEnergy(TFGEnergyTerm):
    """Pluggable experimental SAXS radius-of-gyration (`Rg`) restraint potential."""

    name = "E_saxs_rg"

    def __init__(
        self,
        atom_indices: np.ndarray,
        rg_target: float,
        *,
        tolerance: float = 0.0,
        eps: float = 1e-8,
    ) -> None:
        self._idx = np.asarray(atom_indices, dtype=np.int64).reshape(-1)
        self.rg_target = float(rg_target)
        self.tolerance = float(tolerance)
        self.eps = float(eps)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        if len(self._idx) < 2:
            return x.sum(dim=(-1, -2)) * 0.0
        idx = torch.from_numpy(self._idx).to(device=x.device)
        pts = x[:, idx, :]
        centered = pts - pts.mean(dim=-2, keepdim=True)
        rg = torch.sqrt(torch.mean(torch.sum(centered * centered, dim=-1), dim=-1) + self.eps)
        diff = F.relu(torch.abs(rg - self.rg_target) - self.tolerance)
        return 0.5 * diff * diff


class CryoEMMapEnergy(TFGEnergyTerm):
    """Pluggable differentiable 3D Gaussian electron-density map cross-correlation loss (`1 - CC`)."""

    name = "E_cryoem_map"

    def __init__(
        self,
        grid_coords: np.ndarray,
        target_density: np.ndarray,
        *,
        atom_indices: Optional[np.ndarray] = None,
        atom_weights: Optional[np.ndarray] = None,
        sigma_angstrom: float = 2.0,
        eps: float = 1e-8,
    ) -> None:
        self._grid = np.asarray(grid_coords, dtype=np.float64).reshape(-1, 3)
        self._target = np.asarray(target_density, dtype=np.float64).reshape(-1)
        assert len(self._grid) == len(self._target) and len(self._grid) >= 2
        self._idx = None if atom_indices is None else np.asarray(atom_indices, dtype=np.int64).reshape(-1)
        self._aw = None if atom_weights is None else np.asarray(atom_weights, dtype=np.float64).reshape(-1)
        self.sigma = float(sigma_angstrom)
        self.eps = float(eps)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        grid = torch.from_numpy(self._grid).to(device=x.device, dtype=x.dtype)     # [G, 3]
        tgt = torch.from_numpy(self._target).to(device=x.device, dtype=x.dtype)    # [G]
        pts = x if self._idx is None else x[:, torch.from_numpy(self._idx).to(device=x.device), :]
        # Squared distances [B, G, A]
        d2 = torch.sum((grid[None, :, None, :] - pts[:, None, :, :]) ** 2, dim=-1)
        gauss = torch.exp(-0.5 * d2 / (self.sigma * self.sigma))
        if self._aw is not None:
            aw = torch.from_numpy(self._aw).to(device=x.device, dtype=x.dtype)
            rho = torch.sum(gauss * aw[None, None, :], dim=-1)
        else:
            rho = torch.sum(gauss, dim=-1)
        # Differentiable negative Pearson correlation (1 - CC)
        rc = rho - rho.mean(dim=-1, keepdim=True)
        tc = tgt - tgt.mean()
        num = torch.sum(rc * tc[None, :], dim=-1)
        den = torch.sqrt(torch.sum(rc * rc, dim=-1) * torch.sum(tc * tc) + self.eps)
        return 1.0 - (num / den)


class ReactivityHintEnergy(TFGEnergyTerm):
    """Pluggable differentiable 1D SHAPE/DMS probing potential via soft 3D unpairedness `u_3d(x)`."""

    name = "E_reactivity_hint"

    def __init__(
        self,
        c1p_atom_idx: np.ndarray,
        sequence: str,
        reactivity: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        *,
        d_lo: float = 9.0,
        d_hi: float = 11.6,
        slope: float = 0.55,
        eps: float = 1e-8,
    ) -> None:
        self._c1 = np.asarray(c1p_atom_idx, dtype=np.int64).reshape(-1)
        seq_u = sequence.upper().replace("T", "U")
        L = len(seq_u)
        assert len(self._c1) == L
        r = np.clip(np.asarray(reactivity, dtype=np.float64).reshape(-1), 0.0, 1.0)
        assert len(r) == L
        vm = np.ones(L, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).reshape(-1)
        vm = vm & (self._c1 >= 0) & np.isfinite(r)
        wc = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            for j in range(i + 4, L):
                if (seq_u[i], seq_u[j]) in WC_PAIRS and self._c1[i] >= 0 and self._c1[j] >= 0:
                    wc[i, j] = wc[j, i] = 1.0
        self._r = r
        self._vm = vm
        self._wc = wc
        self.d_lo = float(d_lo)
        self.d_hi = float(d_hi)
        self.slope = float(slope)
        self.eps = float(eps)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        if not self._vm.any():
            return x.sum(dim=(-1, -2)) * 0.0
        c1 = torch.from_numpy(np.maximum(self._c1, 0)).to(device=x.device)
        wc = torch.from_numpy(self._wc).to(device=x.device, dtype=x.dtype)
        r_exp = torch.from_numpy(self._r).to(device=x.device, dtype=x.dtype)
        vm = torch.from_numpy(self._vm).to(device=x.device, dtype=x.dtype)
        pts = x[:, c1, :]  # [B, L, 3]
        d = torch.sqrt(torch.sum((pts[:, :, None, :] - pts[:, None, :, :]) ** 2, dim=-1) + self.eps)
        p_ij = wc[None, :, :] * torch.sigmoid((self.d_hi - d) / self.slope) * torch.sigmoid((d - self.d_lo) / self.slope)
        # Smooth log-domain product: u_3d(i) = prod_j (1 - p_ij)
        u_3d = torch.exp(torch.sum(torch.log(torch.clamp(1.0 - p_ij, min=1e-4)), dim=-1))
        diff = (u_3d - r_exp[None, :]) * vm[None, :]
        return 0.5 * torch.sum(diff * diff, dim=-1) / torch.clamp(vm.sum(), min=1.0)


class MultiConformerRepulsionEnergy(TFGEnergyTerm):
    """SE(3)-invariant inter-sample `C1'` distance-matrix repulsion for multi-conformer generation (`B >= 2`)."""

    name = "E_repel_multi"

    def __init__(
        self,
        c1p_atom_idx: np.ndarray,
        *,
        margin_angstrom: float = 2.5,
        eps: float = 1e-8,
    ) -> None:
        idx = np.asarray(c1p_atom_idx, dtype=np.int64)
        self._c1 = idx[idx >= 0]
        self.margin = float(margin_angstrom)
        self.eps = float(eps)

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        if B < 2 or len(self._c1) < 3:
            return x.sum(dim=(-1, -2)) * 0.0
        idx = torch.from_numpy(self._c1).to(device=x.device)
        pts = x[:, idx, :]  # [B, L, 3]
        # Pairwise distance matrices [B, L, L]
        dmat = torch.sqrt(torch.sum((pts[:, :, None, :] - pts[:, None, :, :]) ** 2, dim=-1) + self.eps)
        per_b = [pts.sum() * 0.0 for _ in range(B)]
        n_pairs = 0
        for i in range(B):
            for j in range(i + 1, B):
                dm_rms = torch.sqrt(torch.mean((dmat[i] - dmat[j]) ** 2) + self.eps)
                pen = 0.5 * (F.relu(self.margin - dm_rms) ** 2)
                per_b[i] = per_b[i] + pen
                per_b[j] = per_b[j] + pen
                n_pairs += 1
        scale = 1.0 / float(max(B - 1, 1))
        return torch.stack(per_b, dim=0) * scale


@dataclass
class WeightedTermSpec:
    term: TFGEnergyTerm
    weight: float
    sigma_min: float = 0.0
    sigma_max: float = 10.0
    ramp_frac: float = 0.15


def sigma_window_envelope(sigma: float, sigma_min: float, sigma_max: float, ramp_frac: float = 0.15) -> float:
    """Smooth `[0, 1]` cosine activation window in `sigma`; strictly `0.0` outside `[sigma_min, sigma_max]`."""
    if sigma < sigma_min or sigma > sigma_max or sigma_max <= sigma_min:
        return 0.0
    span = sigma_max - sigma_min
    ramp = max(1e-6, ramp_frac * span)
    w = 1.0
    if sigma < sigma_min + ramp:
        t = (sigma - sigma_min) / ramp
        w = min(w, 0.5 * (1.0 - math.cos(math.pi * t)))
    if sigma > sigma_max - ramp:
        t = (sigma_max - sigma) / ramp
        w = min(w, 0.5 * (1.0 - math.cos(math.pi * t)))
    return float(max(0.0, min(1.0, w)))


class CompositeTFGGuide:
    """Composable Phase 2 TFG guide with per-term `sigma` windows, per-atom L2 clip, and global RMS step cap."""

    def __init__(
        self,
        terms: Sequence[WeightedTermSpec],
        *,
        step_size: float = 0.15,
        max_atom_step: float = 0.25,
        max_rms_step: float = 0.15,
        final_polish_steps: int = 0,
        final_polish_lr: float = 0.08,
        final_polish_terms: Optional[Sequence[WeightedTermSpec]] = None,
    ) -> None:
        self.terms = list(terms)
        self.step_size = float(step_size)
        self.max_atom_step = float(max_atom_step)
        self.max_rms_step = float(max_rms_step)
        self.final_polish_steps = int(final_polish_steps)
        self.final_polish_lr = float(final_polish_lr)
        self.final_polish_terms = list(final_polish_terms) if final_polish_terms is not None else []
        self.telemetry: Dict[str, Any] = {
            "n_active_steps": 0,
            "n_skipped_steps": 0,
            "max_atom_step_applied": 0.0,
            "term_energy_last": {},
        }

    def compute_step(self, x_denoised: torch.Tensor, sigma: float) -> torch.Tensor:
        """Return clipped guidance displacement `dx [B, A, 3]` on clean estimate `x_denoised`."""
        active: List[Tuple[WeightedTermSpec, float]] = []
        for spec in self.terms:
            if spec.weight == 0.0:
                continue
            env = sigma_window_envelope(sigma, spec.sigma_min, spec.sigma_max, spec.ramp_frac)
            if env > 0.0:
                active.append((spec, spec.weight * env))
        if not active:
            self.telemetry["n_skipped_steps"] += 1
            return torch.zeros_like(x_denoised)

        with torch.enable_grad():
            x_var = x_denoised.detach().clone().requires_grad_(True)
            total_e = x_var.sum() * 0.0
            last_e: Dict[str, float] = {}
            for spec, eff_w in active:
                e_b = spec.term.energy(x_var)
                e_sum = e_b.sum()
                total_e = total_e + eff_w * e_sum
                last_e[spec.term.name] = float(e_b.detach().mean().item())
            (grad,) = torch.autograd.grad(total_e, x_var, create_graph=False)

        if not torch.isfinite(grad).all():
            return torch.zeros_like(x_denoised)

        dx = -self.step_size * grad.detach()
        # 1. Strict per-atom L2 norm clip (prevents single-atom bond explosions!)
        atom_norms = torch.linalg.vector_norm(dx, dim=-1, keepdim=True)
        clip_scale = torch.clamp(self.max_atom_step / torch.clamp(atom_norms, min=1e-8), max=1.0)
        dx = dx * clip_scale
        # 2. Global per-sample RMS step cap (preserves global fold stability!)
        rms = torch.sqrt(torch.mean(torch.sum(dx * dx, dim=-1), dim=-1, keepdim=True).unsqueeze(-1) + 1e-12)
        rms_scale = torch.clamp(self.max_rms_step / torch.clamp(rms, min=1e-8), max=1.0)
        dx = dx * rms_scale

        self.telemetry["n_active_steps"] += 1
        self.telemetry["max_atom_step_applied"] = max(
            self.telemetry["max_atom_step_applied"],
            float(torch.linalg.vector_norm(dx, dim=-1).max().item()),
        )
        self.telemetry["term_energy_last"] = last_e
        return dx

    def run_final_geometry_polish(self, x_final: torch.Tensor) -> torch.Tensor:
        """Optional pure-geometry differentiable cleanup (`E_clash + E_o3p` ONLY, zero Hpolish O3'-P breakage)."""
        if self.final_polish_steps <= 0 or not self.final_polish_terms:
            return x_final
        x_cur = x_final.detach().clone()
        for _ in range(self.final_polish_steps):
            with torch.enable_grad():
                x_var = x_cur.detach().clone().requires_grad_(True)
                total_e = x_var.sum() * 0.0
                for spec in self.final_polish_terms:
                    if spec.weight != 0.0:
                        total_e = total_e + spec.weight * spec.term.energy(x_var).sum()
                (grad,) = torch.autograd.grad(total_e, x_var, create_graph=False)
            if not torch.isfinite(grad).all():
                break
            dx = -self.final_polish_lr * grad.detach()
            an = torch.linalg.vector_norm(dx, dim=-1, keepdim=True)
            dx = dx * torch.clamp(0.15 / torch.clamp(an, min=1e-8), max=1.0)
            x_cur = x_cur + dx
        return x_cur
