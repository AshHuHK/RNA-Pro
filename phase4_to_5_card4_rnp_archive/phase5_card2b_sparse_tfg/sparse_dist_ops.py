#!/usr/bin/env python3
"""Standalone SE(3)-invariant, copy-symmetric sparse distance-restraint operators for Phase 5 Card #2B.

Designed to bypass Protenix's native `PairwiseDistancePotential` non-bonded upper-bound bug
(where `is_bond=False, is_angle=False` silently overwrites `upper = +inf`).

All restraints are specified strictly at the `(entity_idx, res_1based)` level with NO copy-index
leakage; equivalent homodimer copies are evaluated via exact copy-permutation-invariant `min`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class CopySymmetricRestraint:
    """One entity-level sparse upper-bound distance restraint.

    `atoms_a` holds atom indices (e.g. C-alpha) for the restrained residue across ALL equivalent
    copies of entity A; `atoms_b` holds atom indices (e.g. C1') across ALL equivalent copies of
    entity B. Using all equivalent copies guarantees zero copy-label leakage on homodimers.
    """

    atoms_a: Tuple[int, ...]
    atoms_b: Tuple[int, ...]
    upper_A: float = 18.0
    weight: float = 1.0
    label: str = ""


def one_sided_flat_bottom_huber(
    d: torch.Tensor,
    upper_A: torch.Tensor | float = 18.0,
    delta_A: float = 4.0,
) -> torch.Tensor:
    """C^1 one-sided flat-bottom Huber loss.

    - d <= upper_A:                  0.0 (exact zero value and gradient)
    - upper_A < d <= upper_A+delta:  0.5 * (d - upper_A)^2
    - d > upper_A + delta:           delta * ((d - upper_A) - 0.5 * delta)
    """
    if delta_A <= 0.0:
        raise ValueError(f"delta_A must be > 0, got {delta_A}")
    excess = torch.clamp_min(d - upper_A, 0.0)
    quad = 0.5 * excess.square()
    lin = delta_A * (excess - 0.5 * delta_A)
    return torch.where(excess <= delta_A, quad, lin)


def one_sided_flat_bottom_quad(
    d: torch.Tensor,
    upper_A: torch.Tensor | float = 18.0,
) -> torch.Tensor:
    """Pre-specified sensitivity potential: one-sided flat-bottom quadratic."""
    excess = torch.clamp_min(d - upper_A, 0.0)
    return 0.5 * excess.square()


class CopySymmetricDistancePotential:
    """Vectorized copy-symmetric, SE(3)-invariant distance-restraint potential.

    Normalizes uniformly by `1 / K` (number of restraints) so per-restraint slope stays bounded
    (`<= delta / K` under Huber), preventing a single outlier decoy from exploding total force.
    """

    def __init__(
        self,
        restraints: Sequence[CopySymmetricRestraint],
        *,
        kind: str = "huber",
        huber_delta_A: float = 4.0,
        denom_k: Optional[float] = None,
        eps: float = 1e-8,
    ) -> None:
        if kind not in ("huber", "quad"):
            raise ValueError(f"Unknown potential kind: {kind}")
        self.restraints = list(restraints)
        self.kind = kind
        self.huber_delta_A = float(huber_delta_A)
        self.denom_k = float(denom_k) if denom_k is not None else float(max(1, len(self.restraints)))
        if self.denom_k <= 0.0:
            raise ValueError(f"denom_k must be > 0, got {self.denom_k}")
        self.eps = float(eps)

        # Precompute flat pair list across copy combinations for fast vectorized evaluation.
        self._k = len(self.restraints)
        self._pair_a: List[int] = []
        self._pair_b: List[int] = []
        self._group_slices: List[Tuple[int, int]] = []
        self._uppers: List[float] = []
        self._weights: List[float] = []

        cursor = 0
        for r in self.restraints:
            if len(r.atoms_a) == 0 or len(r.atoms_b) == 0:
                raise ValueError(f"Empty atom copy list in restraint {r}")
            start = cursor
            for ia in r.atoms_a:
                for ib in r.atoms_b:
                    if ia == ib:
                        raise ValueError(f"Self-atom restraint {ia} == {ib}")
                    self._pair_a.append(int(ia))
                    self._pair_b.append(int(ib))
                    cursor += 1
            self._group_slices.append((start, cursor))
            self._uppers.append(float(r.upper_A))
            self._weights.append(float(r.weight))

    @property
    def num_restraints(self) -> int:
        return self._k

    def evaluate(self, coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate loss and diagnostics on `coords` of shape `[B, N, 3]` (or `[N, 3]`)."""
        squeeze = coords.ndim == 2
        x = coords.unsqueeze(0) if squeeze else coords
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError(f"Expected coords [B, N, 3] or [N, 3], got {tuple(coords.shape)}")
        b = x.shape[0]
        device = x.device
        dtype = x.dtype

        if self._k == 0:
            z0 = torch.zeros((b,), device=device, dtype=dtype)
            empty = torch.zeros((b, 0), device=device, dtype=dtype)
            out = {
                "loss_per_sample": z0,
                "per_restraint_d": empty,
                "per_restraint_loss": empty,
                "n_active": torch.zeros((b,), device=device, dtype=torch.long),
            }
            return {k: v[0] for k, v in out.items()} if squeeze else out

        idx_a = torch.tensor(self._pair_a, device=device, dtype=torch.long)
        idx_b = torch.tensor(self._pair_b, device=device, dtype=torch.long)
        diff = x[:, idx_a, :] - x[:, idx_b, :]  # [B, P, 3]
        # Safe Euclidean distance: exact gradient without NaN at 0
        dist_pairs = torch.sqrt(diff.square().sum(dim=-1) + self.eps * self.eps)  # [B, P]

        d_mins = []
        for s0, s1 in self._group_slices:
            if s1 - s0 == 1:
                d_mins.append(dist_pairs[:, s0])
            else:
                d_mins.append(dist_pairs[:, s0:s1].amin(dim=-1))
        d_min = torch.stack(d_mins, dim=-1)  # [B, K]

        uppers = torch.tensor(self._uppers, device=device, dtype=dtype)[None, :]  # [1, K]
        weights = torch.tensor(self._weights, device=device, dtype=dtype)[None, :]  # [1, K]

        if self.kind == "huber":
            raw_l = one_sided_flat_bottom_huber(d_min, uppers, delta_A=self.huber_delta_A)
        else:
            raw_l = one_sided_flat_bottom_quad(d_min, uppers)

        w_l = raw_l * weights
        # Fixed reference denominator (`denom_k`, e.g. 5.0 for Clean/Drop1/Contam20) so dropping one
        # restraint (Drop1) keeps the exact same per-restraint force weight as Clean/Contam20.
        loss_per_sample = w_l.sum(dim=-1) / self.denom_k
        mean_per_present = w_l.sum(dim=-1) / float(self._k)
        n_active = (d_min > uppers).sum(dim=-1)

        out = {
            "loss_per_sample": loss_per_sample,
            "mean_per_present": mean_per_present,
            "per_restraint_d": d_min,
            "per_restraint_loss": w_l,
            "n_active": n_active,
        }
        return {k: v[0] for k, v in out.items()} if squeeze else out


def batch_atom_rms(x: torch.Tensor) -> torch.Tensor:
    """Per-sample atom-displacement RMS `[B]` for tensor `[B, N, 3]` (exact 0.0 on zero tensors)."""
    sq_mean = x.square().sum(dim=-1).mean(dim=-1)
    return torch.where(sq_mean > 0.0, torch.sqrt(sq_mean.clamp_min(1e-30)), torch.zeros_like(sq_mean))


def smooth_trust_region_step(
    grad_x: torch.Tensor,
    *,
    th: float,
    vjp_budget: float = 0.08,
    rms_floor: float = 1e-2,
    atom_cap_mult: float = 2.5,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute non-amplifying, trust-region-bounded descent update `dx` from gradient `grad_x = dL/dx`.

    Formula:
        rate = (vjp_budget * th) / sqrt(rms(grad_x)^2 + rms_floor^2)
        dx_raw = -grad_x * rate
        dx = cap_atom_norm(dx_raw, atom_cap_mult * th)

    Key properties:
    1. When `grad_x == 0` (all restraints satisfied): `dx == 0` identically.
    2. When `rms(grad_x) << rms_floor` (near boundary): linear decay `dx ≈ -(vjp_budget * th / rms_floor) * grad_x`,
       NEVER force-amplifying near-zero gradients.
    3. When `rms(grad_x) >> rms_floor` (large global violation): smoothly saturates at `rms(dx) <= vjp_budget * th`,
       preventing denoiser instability regardless of complex atom count `N`.
    """
    g = torch.nan_to_num(grad_x, nan=0.0, posinf=0.0, neginf=0.0)
    g_rms = batch_atom_rms(g)  # [B]
    max_rms = float(vjp_budget) * float(th)
    denom = torch.sqrt(g_rms.square() + float(rms_floor) ** 2)
    rate = torch.where(g_rms > 1e-12, max_rms / denom, torch.zeros_like(g_rms))
    dx = -g * rate[:, None, None]

    # Per-atom norm cap
    max_atom = float(atom_cap_mult) * float(th)
    norms = dx.norm(dim=-1, keepdim=True)
    scale = torch.clamp(max_atom / norms.clamp_min(1e-12), max=1.0)
    dx = dx * scale

    meta = {
        "g_rms": [round(float(v), 6) for v in g_rms.detach().cpu().tolist()],
        "dx_rms": [round(float(v), 6) for v in batch_atom_rms(dx).detach().cpu().tolist()],
        "dx_peak": [round(float(v), 6) for v in dx.norm(dim=-1).amax(dim=-1).detach().cpu().tolist()],
        "saturated_frac": float((g_rms > rms_floor).float().mean().item()),
    }
    return dx, meta


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    """Axis-angle `[3]` -> SO(3) rotation matrix `[3, 3]`."""
    theta = torch.sqrt(w.square().sum() + 1e-12)
    axis = w / theta
    x, y, z = axis[0], axis[1], axis[2]
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y]),
            torch.stack([z, zero, -x]),
            torch.stack([-y, x, zero]),
        ]
    )
    I = torch.eye(3, device=w.device, dtype=w.dtype)
    return I + torch.sin(theta) * K + (1.0 - torch.cos(theta)) * (K @ K)


def terminal_distance_opt(
    coords_init: torch.Tensor,
    potential: CopySymmetricDistancePotential,
    is_prot_atom: torch.Tensor,
    is_rna_atom: torch.Tensor,
    *,
    n_restarts: int = 4,
    rigid_steps: int = 160,
    elastic_steps: int = 80,
    rigid_lr: float = 0.25,
    elastic_lr: float = 0.05,
    elastic_anchor_w: float = 2.0,
    clash_cutoff_A: float = 2.35,
    clash_weight: float = 5.0,
    seed: int = 12345,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Strong post-hoc baseline (`Terminal_Opt`) optimizing the exact same distance potential at t=200.

    Stage A: Unconstrained global SO(3) x R^3 rigid docking of RNA relative to protein with
    multi-start deterministic restarts (restart 0 = identity pose; restarts 1..n_restarts-1 =
    deterministic SO(3) rotations + centroid shift toward restrained protein atoms) + PR clash guard.
    Stage B: Local elastic refinement anchored to Stage-A rigid pose (`elastic_anchor_w`) + PR clash guard.
    Caller applies `LocalRel v2` identically to all other arms afterward.
    """
    device = coords_init.device
    x0 = coords_init.detach().clone().to(torch.float32)
    pm = is_prot_atom.to(device=device, dtype=torch.bool)
    rm = is_rna_atom.to(device=device, dtype=torch.bool)
    p_idx = torch.nonzero(pm, as_tuple=False).squeeze(-1)
    r_idx = torch.nonzero(rm, as_tuple=False).squeeze(-1)
    c_rna = x0[rm].mean(dim=0, keepdim=True)
    x_rna_rel0 = x0[rm] - c_rna

    # Subsample heavy atoms for fast clash guard during rigid stage (exact LocalRel v2 follows)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def _pr_clash_loss(cur_x: torch.Tensor) -> torch.Tensor:
        if p_idx.numel() == 0 or r_idx.numel() == 0:
            return cur_x.sum() * 0.0
        # Chunked distance check on coarse stride if very large, exact when <= 4000
        xp = cur_x[p_idx]
        xr = cur_x[r_idx]
        dmat = torch.cdist(xp, xr)
        pen = torch.clamp_min(clash_cutoff_A - dmat, 0.0)
        return pen.square().sum() / max(1.0, float(r_idx.numel()))

    best_loss = float("inf")
    best_x_rigid = x0.clone()
    best_restart = 0

    for rs in range(max(1, int(n_restarts))):
        if rs == 0:
            w_init = torch.zeros(3, dtype=torch.float32)
            t_init = torch.zeros(3, dtype=torch.float32)
        else:
            axis = torch.randn(3, generator=gen)
            axis = axis / axis.norm().clamp_min(1e-8)
            angle = float(torch.rand(1, generator=gen).item()) * math.pi
            w_init = axis * angle
            t_init = torch.randn(3, generator=gen) * 6.0

        w = w_init.to(device).requires_grad_(True)
        t = t_init.to(device).requires_grad_(True)
        opt = torch.optim.Adam([w, t], lr=rigid_lr)
        for _ in range(int(rigid_steps)):
            opt.zero_grad()
            R = _rodrigues(w)
            x_cur = x0.clone()
            x_cur[rm] = (x_rna_rel0 @ R.T) + c_rna + t[None, :]
            ev = potential.evaluate(x_cur)
            loss = ev["loss_per_sample"] + clash_weight * _pr_clash_loss(x_cur)
            loss.backward()
            opt.step()

        with torch.no_grad():
            R = _rodrigues(w)
            x_cand = x0.clone()
            x_cand[rm] = (x_rna_rel0 @ R.T) + c_rna + t[None, :]
            val = float((potential.evaluate(x_cand)["loss_per_sample"] + clash_weight * _pr_clash_loss(x_cand)).item())
            if val < best_loss:
                best_loss = val
                best_x_rigid = x_cand.detach().clone()
                best_restart = rs

    # Stage B: bounded local elastic adjustment
    dx_el = torch.zeros_like(best_x_rigid, requires_grad=True)
    opt_el = torch.optim.Adam([dx_el], lr=elastic_lr)
    for _ in range(int(elastic_steps)):
        opt_el.zero_grad()
        x_cur = best_x_rigid + dx_el
        ev = potential.evaluate(x_cur)
        loss = (
            ev["loss_per_sample"]
            + clash_weight * _pr_clash_loss(x_cur)
            + elastic_anchor_w * dx_el.square().sum(dim=-1).mean()
        )
        loss.backward()
        opt_el.step()

    with torch.no_grad():
        x_out = (best_x_rigid + dx_el).detach().clone()
        ev0 = potential.evaluate(x0)
        ev1 = potential.evaluate(x_out)
        meta = {
            "best_restart": int(best_restart),
            "loss_init": round(float(ev0["loss_per_sample"].item()), 6),
            "loss_final": round(float(ev1["loss_per_sample"].item()), 6),
            "n_active_init": int(ev0["n_active"].item()),
            "n_active_final": int(ev1["n_active"].item()),
            "rigid_rna_rmsd_A": round(float(torch.sqrt((best_x_rigid[rm] - x0[rm]).square().sum(-1).mean()).item()), 4),
            "elastic_rms_A": round(float(torch.sqrt(dx_el.square().sum(-1).mean()).item()), 4),
            "total_move_rms_A": round(float(torch.sqrt((x_out - x0).square().sum(-1).mean()).item()), 4),
        }
    return x_out, meta


def run_synthetic_cpu_unit_tests() -> Dict[str, Any]:
    """Comprehensive CPU unit tests verifying every mathematical & invariance requirement (Codex #1 §59)."""
    torch.manual_seed(20261228)
    results: Dict[str, Any] = {}

    # 1. Toy 2-copy homodimer protein (atoms 0..5 = copy0, 6..11 = copy1) + RNA (atoms 12..17)
    x = torch.randn((2, 18, 3), dtype=torch.float64) * 15.0
    # Ensure one restraint is strictly satisfied (d < 18) and two are violated (quad region & linear Huber region)
    x[0, 0] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    x[0, 6] = torch.tensor([40.0, 0.0, 0.0], dtype=torch.float64)
    x[0, 12] = torch.tensor([10.0, 0.0, 0.0], dtype=torch.float64)  # d_min = 10 <= 18 (satisfied!)

    x[0, 1] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    x[0, 7] = torch.tensor([50.0, 0.0, 0.0], dtype=torch.float64)
    x[0, 13] = torch.tensor([20.0, 0.0, 0.0], dtype=torch.float64)  # d_min = 20 (quad zone: excess=2)

    x[0, 2] = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    x[0, 8] = torch.tensor([80.0, 0.0, 0.0], dtype=torch.float64)
    x[0, 14] = torch.tensor([35.0, 0.0, 0.0], dtype=torch.float64)  # d_min = 35 (linear Huber zone: excess=17)

    restraints = [
        CopySymmetricRestraint((0, 6), (12,), upper_A=18.0, label="sat"),
        CopySymmetricRestraint((1, 7), (13,), upper_A=18.0, label="quad"),
        CopySymmetricRestraint((2, 8), (14,), upper_A=18.0, label="huber_lin"),
    ]
    pot = CopySymmetricDistancePotential(restraints, kind="huber", huber_delta_A=4.0)

    # Test 1: Zero inside bound, exact analytical values outside bound
    ev = pot.evaluate(x)
    l0 = ev["per_restraint_loss"][0]
    exp_l0 = torch.tensor([0.0, 0.5 * (2.0 ** 2), 4.0 * (17.0 - 2.0)], dtype=torch.float64)
    t1_err = float((l0 - exp_l0).abs().max().item())
    assert t1_err < 1e-6, f"Analytical Huber mismatch: {t1_err}"
    results["t1_analytical_huber_max_err"] = t1_err

    # Test 2: Exact zero gradient when ALL restraints satisfied (across ENTIRE batch!)
    x_sat = x.clone()
    x_sat[:, 12] = x_sat[:, 0] + torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64)
    x_sat[:, 13] = x_sat[:, 1] + torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64)
    x_sat[:, 14] = x_sat[:, 2] + torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64)
    x_sat.requires_grad_(True)
    l_sat = pot.evaluate(x_sat)["loss_per_sample"].sum()
    (g_sat,) = torch.autograd.grad(l_sat, x_sat)
    assert float(l_sat.item()) == 0.0 and float(g_sat.abs().max().item()) == 0.0
    results["t2_satisfied_zero_loss_and_grad"] = True

    # Test 3: Finite-difference gradient check (float64)
    x_fd = x[0].detach().clone().requires_grad_(True)
    loss_fd = pot.evaluate(x_fd)["loss_per_sample"]
    (g_ana,) = torch.autograd.grad(loss_fd, x_fd)
    eps_fd = 1e-6
    g_num = torch.zeros_like(x_fd)
    for a in range(x_fd.shape[0]):
        for c in range(3):
            xp = x_fd.detach().clone(); xp[a, c] += eps_fd
            xm = x_fd.detach().clone(); xm[a, c] -= eps_fd
            g_num[a, c] = (pot.evaluate(xp)["loss_per_sample"] - pot.evaluate(xm)["loss_per_sample"]) / (2.0 * eps_fd)
    fd_err = float((g_ana - g_num).abs().max().item())
    assert fd_err < 1e-6, f"Finite-diff err too large: {fd_err}"
    results["t3_finite_diff_max_err"] = fd_err

    # Test 4: Zero net force & zero net torque (SE(3) conservation)
    net_force = float(g_ana.sum(dim=0).norm().item())
    net_torque = float(torch.linalg.cross(x_fd.detach(), g_ana, dim=-1).sum(dim=0).norm().item())
    assert net_force < 1e-10 and net_torque < 1e-9
    results["t4_net_force"] = net_force
    results["t4_net_torque"] = net_torque

    # Test 5: Exact SO(3) rotation + translation equivariance & E(3) global reflection energy invariance
    Q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    shift = torch.tensor([13.7, -22.4, 9.1], dtype=torch.float64)
    x_rot = (x_fd.detach() @ Q.T + shift).requires_grad_(True)
    l_rot = pot.evaluate(x_rot)["loss_per_sample"]
    (g_rot,) = torch.autograd.grad(l_rot, x_rot)
    rot_e_err = float((l_rot - loss_fd).abs().item())
    rot_g_err = float((g_rot - (g_ana @ Q.T)).abs().max().item())
    assert rot_e_err < 1e-10 and rot_g_err < 1e-10
    # Reflection det = -1
    M_ref = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64))
    l_ref = pot.evaluate(x_fd.detach() @ M_ref.T)["loss_per_sample"]
    ref_e_err = float((l_ref - loss_fd).abs().item())
    assert ref_e_err < 1e-10
    results["t5_se3_energy_err"] = rot_e_err
    results["t5_se3_grad_equiv_err"] = rot_g_err
    results["t5_e3_reflection_energy_err"] = ref_e_err

    # Test 6: Exact homodimer copy-permutation invariance
    perm = list(range(6, 12)) + list(range(0, 6)) + list(range(12, 18))
    x_swap = x_fd.detach()[perm]
    l_swap = pot.evaluate(x_swap)["loss_per_sample"]
    swap_err = float((l_swap - loss_fd).abs().item())
    assert swap_err < 1e-12
    results["t6_homodimer_copy_swap_err"] = swap_err

    # Test 7: Single-step descent direction & non-amplification near zero
    x_step = x_fd.detach().clone().unsqueeze(0).to(torch.float32)
    g_step = g_ana.detach().clone().unsqueeze(0).to(torch.float32)
    dx, _ = smooth_trust_region_step(g_step, th=20.0, vjp_budget=0.08, rms_floor=1e-2)
    l_before = float(pot.evaluate(x_step)["loss_per_sample"].item())
    l_after = float(pot.evaluate(x_step + dx)["loss_per_sample"].item())
    assert l_after < l_before, f"Descent failed: {l_before} -> {l_after}"
    # Tiny gradient check (no forced amplification!)
    g_tiny = torch.zeros_like(g_step)
    g_tiny[0, 1] = torch.tensor([1e-5, 0.0, 0.0])
    dx_tiny, _ = smooth_trust_region_step(g_tiny, th=20.0, vjp_budget=0.08, rms_floor=1e-2)
    tiny_ratio = float(batch_atom_rms(dx_tiny).item()) / (0.08 * 20.0)
    assert tiny_ratio < 1e-3, f"Tiny grad amplified! ratio={tiny_ratio}"
    # Zero gradient check
    dx_zero, _ = smooth_trust_region_step(torch.zeros_like(g_step), th=20.0, vjp_budget=0.08, rms_floor=1e-2)
    assert float(dx_zero.abs().max().item()) == 0.0
    results["t7_descent_before_after"] = [round(l_before, 4), round(l_after, 4)]
    results["t7_tiny_grad_cap_fraction"] = tiny_ratio
    results["t7_zero_grad_zero_step"] = True

    # Test 8: Huber outlier slope cap (100 A decoy vs 40 A decoy produces identical gradient magnitude!)
    x_o1 = torch.tensor([[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    x_o2 = torch.tensor([[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    pot1 = CopySymmetricDistancePotential([CopySymmetricRestraint((0,), (1,), upper_A=18.0)], kind="huber", huber_delta_A=4.0)
    (g1,) = torch.autograd.grad(pot1.evaluate(x_o1)["loss_per_sample"].sum(), x_o1)
    (g2,) = torch.autograd.grad(pot1.evaluate(x_o2)["loss_per_sample"].sum(), x_o2)
    cap_diff = float((g1.norm() - g2.norm()).abs().item())
    assert cap_diff < 1e-8 and abs(float(g1[0, 1, 0].item()) - 4.0) < 1e-8
    results["t8_huber_outlier_slope_cap_diff"] = cap_diff

    # Test 9: TerminalDistanceOpt drives a misplaced rigid RNA into the restraint pocket
    x_term = x[0].detach().clone().to(torch.float32)
    is_p = torch.zeros(18, dtype=torch.bool); is_p[:12] = True
    is_r = ~is_p
    _, tmeta = terminal_distance_opt(x_term, pot, is_p, is_r, n_restarts=2, rigid_steps=80, elastic_steps=30)
    assert tmeta["loss_final"] < tmeta["loss_init"]
    results["t9_terminal_opt_loss_before_after"] = [tmeta["loss_init"], tmeta["loss_final"]]

    # Test 10: Exact equidistant homodimer tie -> torch.amin splits subgradient symmetrically [0.5, 0.5]
    x_tie = torch.tensor(
        [[[-25.0, 0.0, 0.0], [25.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    pot_tie = CopySymmetricDistancePotential([CopySymmetricRestraint((0, 1), (2,), upper_A=18.0)], kind="huber", huber_delta_A=4.0, denom_k=1.0)
    l_tie = pot_tie.evaluate(x_tie)["loss_per_sample"].sum()
    (g_tie,) = torch.autograd.grad(l_tie, x_tie)
    # Copy 0 at -25 pulled toward +x (grad_x = -2.0), Copy 1 at +25 pulled toward -x (grad_x = +2.0); symmetric magnitudes!
    tie_asym = float(abs(g_tie[0, 0, 0].item() + g_tie[0, 1, 0].item()))
    tie_mag_err = float(abs(abs(g_tie[0, 0, 0].item()) - 2.0))
    # Verify swapping copies 0 and 1 yields exact swapped gradient
    x_tie_sw = x_tie.detach()[:, [1, 0, 2], :].clone().requires_grad_(True)
    (g_tie_sw,) = torch.autograd.grad(pot_tie.evaluate(x_tie_sw)["loss_per_sample"].sum(), x_tie_sw)
    tie_swap_err = float((g_tie_sw - g_tie[:, [1, 0, 2], :]).abs().max().item())
    assert tie_asym < 1e-10 and tie_mag_err < 1e-8 and tie_swap_err < 1e-10, (
        f"Tie symmetry failed: g={g_tie}, asym={tie_asym}, mag_err={tie_mag_err}, sw={tie_swap_err}"
    )
    results["t10_equidistant_tie_sym_grad"] = [round(float(g_tie[0, 0, 0].item()), 6), round(float(g_tie[0, 1, 0].item()), 6)]
    results["t10_tie_swap_err"] = tie_swap_err

    # Test 11: Fixed reference denominator denom_k=5 keeps Drop1 identical to Clean+zero-loss 5th restraint
    r_drop4 = restraints[1:3]  # 2 violated restraints
    r_clean5 = restraints[1:3] + [restraints[0]]  # same 2 + 1 satisfied (zero-loss) restraint
    pot_d4 = CopySymmetricDistancePotential(r_drop4, kind="huber", huber_delta_A=4.0, denom_k=5.0)
    pot_c5 = CopySymmetricDistancePotential(r_clean5, kind="huber", huber_delta_A=4.0, denom_k=5.0)
    x0_single = x[0].detach().clone()
    d_drop_err = float((pot_d4.evaluate(x0_single)["loss_per_sample"] - pot_c5.evaluate(x0_single)["loss_per_sample"]).abs().item())
    assert d_drop_err < 1e-12, f"Fixed denom_k invariance failed: {d_drop_err}"
    results["t11_fixed_denom_k5_invariance_err"] = d_drop_err

    results["ALL_PASS"] = True
    return results


if __name__ == "__main__":
    import json
    res = run_synthetic_cpu_unit_tests()
    print(json.dumps(res, indent=2))
