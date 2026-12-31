#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-0 Module 0B v2:
Pure-Synthetic Numerical Audit of Zero-VJP Direct-x0 Guidance (Protenix-v2 Minimal B)
and Boltz-2 Potential / Copy-Semantics / Outlier / Physical-Stack / Live-FK / Schema Semantics.

Governing Pre-Locks (Errata v1.2 > Addendum v1.1 > Pre-Lock v1 on any conflict):
- PHASE5_CARD4_STAGE0_PRELOCK_v1.md (b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39)
- PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md (32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0)
- PHASE5_CARD4_STAGE0_PRELOCK_ERRATA_v1.2.md (4c759fa127bd2fa57433e82ebc7a3c8b80f2bea6c076f5e917c7a0d7de38102e)

Strict Boundaries:
- Runs ONLY as UID/GID 65534 (nobody), CUDA_VISIBLE_DEVICES='', network hard-blocked.
- ZERO real targets, ZERO real sequences, ZERO real weights, ZERO historical reports opened.
- ZERO modifications to installed Protenix or boltz 2.2.1 site-packages.
- Purely synthetic constructed inputs; finite checks prove ONLY listed inputs, versions, dtypes, and tolerances.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import socket
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation


ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C4_DIR = ROOT / "RFM_rnp_exec" / "phase5_card4_zero_vjp_guidance"
PROTENIX_ROOT = ROOT / "Protenix"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

import boltz
from boltz.data import const as boltz_const
from boltz.data.feature.featurizerv2 import (
    Boltz2Featurizer,
    process_contact_feature_constraints,
    process_msa_features,
)
from boltz.data.parse import schema as boltz_schema
from boltz.data.types import (
    Chain,
    MSA,
    MSADeletion,
    MSAResidue,
    MSASequence,
    Residue,
    Token,
)
from boltz.model.modules import diffusionv2 as boltz_diffv2
from boltz.model.potentials import potentials as boltz_pot
from protenix.tfg import config as ptx_tfg_cfg
from protenix.tfg import engine as ptx_tfg_eng


PRELOCK_V1_SHA = "b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39"
ADDENDUM_V11_SHA = "32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0"
ERRATA_V12_SHA = "4c759fa127bd2fa57433e82ebc7a3c8b80f2bea6c076f5e917c7a0d7de38102e"


def _block_network() -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE0B_V2")
    socket.socket = _deny  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"STAGE0B_V2_ASSERTION_FAILED: {msg}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_all_code_dependencies() -> Dict[str, Any]:
    """Capture ALL imported local boltz & Protenix modules from sys.modules (Codex #1 §166.3.4),
    separating live imported modules from static-read-only files.
    """
    boltz_pkg_dir = Path(boltz.__file__).resolve().parent
    protenix_pkg_dir = PROTENIX_ROOT.resolve()
    imported: Dict[str, Dict[str, Any]] = {}
    for mod_name in sorted(sys.modules.keys()):
        mod = sys.modules.get(mod_name)
        mfile = getattr(mod, "__file__", None)
        if not mfile:
            continue
        p = Path(mfile).resolve()
        in_boltz = boltz_pkg_dir == p or boltz_pkg_dir in p.parents
        in_ptx = protenix_pkg_dir == p or protenix_pkg_dir in p.parents
        if (in_boltz or in_ptx) and p.is_file():
            imported[mod_name] = {
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
                "sha256": _sha256_file(p),
            }
    static_read_only = {}
    for label, p in [
        ("protenix_generator_static_read", (PROTENIX_ROOT / "protenix" / "model" / "generator.py").resolve()),
        ("boltz_schema_static_read", Path(boltz_schema.__file__).resolve()),
    ]:
        static_read_only[label] = {
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "sha256": _sha256_file(p),
        }
    return {
        "n_imported_local_modules": len(imported),
        "imported_local_modules": imported,
        "static_read_only_files": static_read_only,
    }


# =============================================================================
# Part 0B-1: Protenix rho=0 Direct-x0 & Independent Base Euler WITH Augmentation
# =============================================================================

def _deterministic_seed64(set_id: str, sample_idx: int, step_i: int, rng_item: str) -> int:
    key = f"stage0b_v2|{set_id}|s={sample_idx}|t={step_i}|{rng_item}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def build_explicit_step_indexed_tape(
    set_id: str,
    batch_shape: Tuple[int, ...],
    n_samples: int,
    n_atoms: int,
    n_steps: int,
    dtype: torch.dtype = torch.float64,
    s_trans: float = 1.0,
) -> Dict[str, Any]:
    """Build explicit deterministic step-indexed RNG tape keyed by (set_id, sample_idx, step_i, rng_item)
    covering init_noise AND per-step centre_random_augmentation (SO(3) rot + trans) AND churn_noise.
    """
    b_prod = 1
    for d in batch_shape:
        b_prod *= d

    init_pieces = []
    for s_idx in range(n_samples):
        g = torch.Generator(device="cpu").manual_seed(_deterministic_seed64(set_id, s_idx, -1, "init_noise"))
        init_pieces.append(torch.randn((*batch_shape, 1, n_atoms, 3), generator=g, dtype=dtype))
    init_noise = torch.cat(init_pieces, dim=-3).contiguous()

    steps_tape = []
    for step_i in range(n_steps):
        rot_pieces = []
        tr_pieces = []
        ch_pieces = []
        for s_idx in range(n_samples):
            # Proper SO(3) rotation via numpy PCG64 seeded by exact deterministic key
            np_rng = np.random.default_rng(_deterministic_seed64(set_id, s_idx, step_i, "aug_rot"))
            mats = Rotation.random(num=b_prod, random_state=np_rng).as_matrix()  # [b_prod, 3, 3], float64
            rot_t = torch.from_numpy(mats).to(dtype).reshape(*batch_shape, 1, 3, 3)
            rot_pieces.append(rot_t)

            g_tr = torch.Generator(device="cpu").manual_seed(_deterministic_seed64(set_id, s_idx, step_i, "aug_trans"))
            tr_pieces.append(float(s_trans) * torch.randn((*batch_shape, 1, 3), generator=g_tr, dtype=dtype))

            g_ch = torch.Generator(device="cpu").manual_seed(_deterministic_seed64(set_id, s_idx, step_i, "churn_noise"))
            ch_pieces.append(torch.randn((*batch_shape, 1, n_atoms, 3), generator=g_ch, dtype=dtype))

        steps_tape.append({
            "aug_rot": torch.cat(rot_pieces, dim=-3).contiguous(),      # [..., n_samples, 3, 3]
            "aug_trans": torch.cat(tr_pieces, dim=-2).contiguous(),     # [..., n_samples, 3]
            "churn_noise": torch.cat(ch_pieces, dim=-3).contiguous(),   # [..., n_samples, n_atoms, 3]
        })
    return {"init_noise": init_noise, "steps": steps_tape}


def apply_centre_random_aug_from_tape(x: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """Exact Algorithm 19 / protenix/model/utils.py:centre_random_augmentation using explicit (rot, trans) from tape.
    x: [..., S, N_atom, 3], rot: [..., S, 3, 3], trans: [..., S, 3]
    """
    xc = x - x.mean(dim=-2, keepdim=True)
    # Exact rot_vec_mul convention: (R @ v)_i = sum_j R_{ij} v_j
    x_rot = torch.einsum("...ij,...nj->...ni", rot, xc)
    return (x_rot + trans[..., None, :]).contiguous()


def reference_base_euler_rollout(
    denoise_net: Callable[..., torch.Tensor],
    noise_schedule: torch.Tensor,
    tape: Dict[str, Any],
    step_scale_eta: float,
    gamma0: float,
    gamma_min: float,
    noise_scale_lambda: float,
    dtype: torch.dtype = torch.float64,
) -> Dict[str, Any]:
    """Completely independent reference Protenix Base Euler implementation (matching generator.py L195-265)
    WITH per-step centre_random_augmentation, consuming the explicit shared tape, zero guidance code.
    """
    n_steps = int(noise_schedule.shape[0] - 1)
    x_l = (noise_schedule[0].to(dtype) * tape["init_noise"].to(dtype)).contiguous()
    init_coords = x_l.clone()
    batch_shape = x_l.shape[:-3]
    n_samples = x_l.shape[-3]
    denoiser_calls = 0
    records = []

    for step_i in range(n_steps):
        st = tape["steps"][step_i]
        x_aug = apply_centre_random_aug_from_tape(x_l, st["aug_rot"].to(dtype), st["aug_trans"].to(dtype))

        c_tau_last = noise_schedule[step_i].to(dtype)
        c_tau = noise_schedule[step_i + 1].to(dtype)
        gamma = float(gamma0) if float(c_tau.item()) > float(gamma_min) else 0.0
        t_hat_scalar = c_tau_last * (gamma + 1.0)
        delta_noise = torch.sqrt(torch.clamp(t_hat_scalar ** 2 - c_tau_last ** 2, min=0.0))
        x_noisy = (x_aug + float(noise_scale_lambda) * delta_noise * st["churn_noise"].to(dtype)).contiguous()
        t_hat = t_hat_scalar.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, n_samples).to(dtype).contiguous()

        with torch.no_grad():
            x0 = denoise_net(x_noisy=x_noisy, t_hat_noise_level=t_hat).contiguous()
            denoiser_calls += 1

        delta = (x_noisy - x0) / t_hat[..., None, None]
        dt = c_tau - t_hat
        x_next = (x_noisy + float(step_scale_eta) * dt[..., None, None] * delta).contiguous()

        records.append({
            "step_i": step_i,
            "c_tau": float(c_tau.item()),
            "t_hat_scalar": float(t_hat_scalar.item()),
            "x_aug": x_aug,
            "x_noisy": x_noisy,
            "t_hat": t_hat,
            "x0_out": x0,
            "x_next": x_next,
        })
        x_l = x_next

    return {
        "init_coords": init_coords,
        "x_final": x_l,
        "denoiser_calls": denoiser_calls,
        "step_records": records,
    }


def step_indexed_direct_x0_sampler(
    denoise_net: Callable[..., torch.Tensor],
    noise_schedule: torch.Tensor,
    tape: Dict[str, Any],
    step_scale_eta: float,
    gamma0: float,
    gamma_min: float,
    noise_scale_lambda: float,
    mu: float,
    inner_steps: int,
    potential_energy_and_grad_fn: Optional[Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
    dtype: torch.dtype = torch.float64,
    sample_chunk_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Standalone Zero-VJP direct-x0 coordinate-guidance sampler (NO edit to Protenix/).
    EXPLICIT SIGN CONVENTION:
      - `potential_energy_and_grad_fn(x0, step_i)` returns `(E, +grad_x0_E)` where `grad_x0_E = dE / dx0`.
      - Sampler steps along `grad_log_p = -grad_x0_E`:
            x0_ref <- x0_ref - mu * grad_x0_E = x0_ref + mu * (-grad_x0_E)
      - When `mu == 0.0` or `inner_steps == 0`, skips guidance completely so output is bit-for-bit identical to
        independent `reference_base_euler_rollout` (including centre_random_augmentation).
      - Denoiser runs strictly inside `torch.no_grad()` (ZERO neural VJP).
    """
    n_steps = int(noise_schedule.shape[0] - 1)
    init_full = (noise_schedule[0].to(dtype) * tape["init_noise"].to(dtype)).contiguous()
    batch_shape = init_full.shape[:-3]
    n_samples = init_full.shape[-3]
    chunk_sz = n_samples if (sample_chunk_size is None or sample_chunk_size <= 0) else int(sample_chunk_size)

    final_chunks = []
    init_chunks = []
    step_records: List[Dict[str, Any]] = []
    denoiser_calls = 0
    grad_enabled_in_denoiser_any = False

    for c_start in range(0, n_samples, chunk_sz):
        c_end = min(n_samples, c_start + chunk_sz)
        sl = slice(c_start, c_end)
        x_l = init_full[..., sl, :, :].contiguous()
        init_chunks.append(x_l)
        chunk_steps = []
        for step_i in range(n_steps):
            st = tape["steps"][step_i]
            x_aug = apply_centre_random_aug_from_tape(
                x_l,
                st["aug_rot"][..., sl, :, :].to(dtype),
                st["aug_trans"][..., sl, :].to(dtype),
            )
            c_tau_last = noise_schedule[step_i].to(dtype)
            c_tau = noise_schedule[step_i + 1].to(dtype)
            gamma = float(gamma0) if float(c_tau.item()) > float(gamma_min) else 0.0
            t_hat_scalar = c_tau_last * (gamma + 1.0)
            delta_noise = torch.sqrt(torch.clamp(t_hat_scalar ** 2 - c_tau_last ** 2, min=0.0))
            x_noisy = (x_aug + float(noise_scale_lambda) * delta_noise * st["churn_noise"][..., sl, :, :].to(dtype)).contiguous()
            t_hat = t_hat_scalar.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, c_end - c_start).to(dtype).contiguous()

            with torch.no_grad():
                if torch.is_grad_enabled():
                    grad_enabled_in_denoiser_any = True
                x0 = denoise_net(x_noisy=x_noisy, t_hat_noise_level=t_hat).contiguous()
                denoiser_calls += 1
            _require(not x0.requires_grad, "Denoiser output must not require grad")

            x0_ref = x0.detach().clone()
            delta_x0_total = torch.zeros_like(x0_ref)
            if mu != 0.0 and inner_steps > 0:
                _require(potential_energy_and_grad_fn is not None, "potential_energy_and_grad_fn required when mu != 0")
                for _ in range(inner_steps):
                    e_val, grad_e = potential_energy_and_grad_fn(x0_ref, step_i)
                    _require(torch.isfinite(e_val).all().item() and torch.isfinite(grad_e).all().item(), "Non-finite energy/grad")
                    # EXPLICIT DESCENT SIGN: grad_log_p = -grad_E -> delta = -mu * grad_E
                    step_delta = -float(mu) * grad_e
                    x0_ref = x0_ref + step_delta
                    delta_x0_total = delta_x0_total + step_delta

            direction = (x_noisy - x0_ref) / t_hat[..., None, None]
            dt = c_tau - t_hat
            x_next = (x_noisy + float(step_scale_eta) * dt[..., None, None] * direction).contiguous()
            _require(torch.isfinite(x_next).all().item(), "Non-finite x_next")

            chunk_steps.append({
                "step_i": step_i,
                "c_tau": float(c_tau.item()),
                "t_hat_scalar": float(t_hat_scalar.item()),
                "x_aug": x_aug,
                "x_noisy": x_noisy,
                "t_hat": t_hat,
                "x0_out": x0,
                "x_next": x_next,
                "delta_x0_total": delta_x0_total.contiguous(),
            })
            x_l = x_next

        final_chunks.append(x_l)
        if c_start == 0:
            step_records = chunk_steps
        else:
            for idx_s, rec in enumerate(chunk_steps):
                for fld, cat_dim in (("x_aug", -3), ("x_noisy", -3), ("t_hat", -1), ("x0_out", -3), ("x_next", -3), ("delta_x0_total", -3)):
                    step_records[idx_s][fld] = torch.cat([step_records[idx_s][fld], rec[fld]], dim=cat_dim).contiguous()

    return {
        "init_coords": torch.cat(init_chunks, dim=-3).contiguous(),
        "x_final": torch.cat(final_chunks, dim=-3).contiguous(),
        "denoiser_calls": denoiser_calls,
        "grad_enabled_in_denoiser_any": grad_enabled_in_denoiser_any,
        "step_records": step_records,
    }


def _pair_excess_and_deriv(
    dists: torch.Tensor,
    upper: torch.Tensor,
    variant: str,
    k: float,
    delta: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r = torch.clamp(dists - upper, min=0.0)
    active = dists > upper
    if variant == "linear":
        e = k * r
        de_dr = torch.where(active, torch.full_like(r, float(k)), torch.zeros_like(r))
    elif variant == "huber":
        quad = active & (r <= delta)
        lin = active & (r > delta)
        e = torch.where(quad, 0.5 * (k / delta) * (r ** 2), torch.where(lin, k * (r - 0.5 * delta), torch.zeros_like(r)))
        de_dr = torch.where(quad, (k / delta) * r, torch.where(lin, torch.full_like(r, float(k)), torch.zeros_like(r)))
    elif variant == "cauchy":
        u = r / delta
        e = torch.where(active, 0.5 * k * delta * torch.log1p(u ** 2), torch.zeros_like(r))
        de_dr = torch.where(active, k * u / (1.0 + u ** 2), torch.zeros_like(r))
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return e, de_dr


def lse_contact_energy_and_grad(
    coords: torch.Tensor,
    pair_index: torch.Tensor,
    union_index: torch.Tensor,
    upper_bounds: torch.Tensor,
    union_lambda: float,
    variant: str = "linear",
    k: float = 1.0,
    delta: float = 4.0,
    active_mask: Optional[torch.Tensor] = None,
    pair_weights: Optional[torch.Tensor] = None,
    require_nonempty: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Cancellation-free & stabilization-shifted LogSumExp smooth-min contact potential.
    Supports both single structure `[N_atom, 3]` and arbitrary leading batch/sample dims `[..., N_atom, 3]`.
    Returns `(energy [...], +grad_E [..., N_atom, 3], meta)`.
    """
    if not torch.isfinite(coords).all().item():
        raise ValueError("Non-finite coordinates rejected")
    if not torch.isfinite(upper_bounds).all().item():
        raise ValueError("Non-finite upper_bounds rejected")
    if union_lambda < 0.0 or not math.isfinite(union_lambda):
        raise ValueError(f"Invalid union_lambda={union_lambda}")

    lead_shape = coords.shape[:-2]
    n_atoms = coords.shape[-2]
    if pair_index.shape[1] == 0:
        if require_nonempty:
            raise ValueError("Explicit empty required restraint group rejected")
        return torch.zeros(lead_shape, dtype=coords.dtype, device=coords.device), torch.zeros_like(coords), {"n_active_groups": 0}

    pw = torch.ones(pair_index.shape[1], dtype=coords.dtype, device=coords.device) if pair_weights is None else pair_weights.to(coords.dtype)
    if not torch.isfinite(pw).all().item() or (pw < 0.0).any().item():
        raise ValueError("Invalid pair_weights")

    if active_mask is not None:
        m = active_mask.bool()
        if not m.any().item():
            return torch.zeros(lead_shape, dtype=coords.dtype, device=coords.device), torch.zeros_like(coords), {"n_active_groups": 0, "all_padding_excluded": True}
        pair_index = pair_index[:, m]
        union_index = union_index[m]
        upper_bounds = upper_bounds[m]
        pw = pw[m]

    flat_c = coords.reshape(-1, n_atoms, 3)  # [B, N, 3]
    B = flat_c.shape[0]
    i_idx, j_idx = pair_index[0], pair_index[1]
    diff = flat_c[:, i_idx, :] - flat_c[:, j_idx, :]  # [B, M, 3]
    dists = torch.sqrt((diff ** 2).sum(dim=-1))       # [B, M]
    safe_dists = torch.where(dists > 0.0, dists, torch.ones_like(dists))
    unit_vec = torch.where((dists > 0.0).unsqueeze(-1), diff / safe_dists.unsqueeze(-1), torch.zeros_like(diff))

    e, de_dr = _pair_excess_and_deriv(dists, upper_bounds.to(coords.dtype).unsqueeze(0), variant=variant, k=k, delta=delta)  # [B, M]

    uniq_groups = torch.unique(union_index, sorted=True)
    total_energy = torch.zeros((B,), dtype=coords.dtype, device=coords.device)
    weights = torch.zeros_like(e)
    per_group_energies: Dict[int, Any] = {}

    for g_val in uniq_groups.tolist():
        g_mask = union_index == g_val
        eg = e[:, g_mask]       # [B, ng]
        pw_g = pw[g_mask]       # [ng]
        pw_sum = pw_g.sum()
        _require(float(pw_sum.item()) > 0.0, f"Zero weight sum in group {g_val}")
        p_norm = pw_g / pw_sum  # [ng], sums to 1

        if union_lambda == 0.0:
            Eg = (eg * p_norm.unsqueeze(0)).sum(dim=-1)
            wg = p_norm.unsqueeze(0).expand_as(eg)
        else:
            lam = float(union_lambda)
            m_min = eg.min(dim=-1, keepdim=True).values  # [B, 1]
            shifted = -lam * (eg - m_min)                # <= 0
            # Weighted cancellation-free log1p(sum p_k * expm1(shifted_k))
            w_expm1 = (p_norm.unsqueeze(0) * torch.expm1(shifted)).sum(dim=-1)
            lse_mean = torch.log1p(w_expm1)
            Eg = m_min.squeeze(-1) - lse_mean / lam
            # Exact weighted softmax: p_k * exp(shifted_k) / sum_j p_j * exp(shifted_j)
            log_p = torch.log(torch.clamp(p_norm, min=1e-300)).unsqueeze(0)
            wg = torch.softmax(shifted + log_p, dim=-1)
        total_energy = total_energy + Eg
        weights[:, g_mask] = wg
        per_group_energies[int(g_val)] = float(Eg[0].item()) if B == 1 else [float(x) for x in Eg.tolist()]

    coeff = (weights * de_dr).unsqueeze(-1) * unit_vec  # [B, M, 3]
    grad = torch.zeros_like(flat_c)
    for b_i in range(B):
        grad[b_i].index_add_(0, i_idx, coeff[b_i])
        grad[b_i].index_add_(0, j_idx, -coeff[b_i])

    out_e = total_energy.reshape(lead_shape)
    out_g = grad.reshape(coords.shape)
    return out_e, out_g, {
        "n_active_groups": int(uniq_groups.numel()),
        "per_group_energies": per_group_energies,
        "weights": [float(x) for x in weights[0].tolist()] if B == 1 else weights.tolist(),
        "min_weight": float(weights.min().item()),
        "max_weight": float(weights.max().item()),
    }


def run_part_0b1_protenix_direct_x0() -> Dict[str, Any]:
    # 1. Reproduce BOTH TFGEngine.step extra-randn_like call sequences & verify EXACT 1 extra draw
    cfg_dict = {
        "enable": True, "rho": 0.0, "mu": 0.0,
        "mc": {"std": 0.0, "batch": 1},
        "steps": {"tfg_outer": 1, "tfg_inner": 0, "projection_outer": 0, "projection_inner": 0},
        "terms": {"PairwiseDistancePotential": {"weight": 0.0}},
    }
    parsed_cfg = ptx_tfg_cfg.parse_tfg_config(cfg_dict)
    _require(parsed_cfg.rho == 0.0 and parsed_cfg.mu == 0.0 and parsed_cfg.eps_std == 0.0, "TFGConfig mismatch")

    def _dummy_denoise(x_noisy, t_hat_noise_level, **kwargs):
        return 0.5 * x_noisy

    dummy_tfg_feats = {
        "ref_element": torch.zeros((4, 128), dtype=torch.float32),
        "pairwise_distance_index": torch.zeros((2, 0), dtype=torch.long),
        "pairwise_distance_is_bond": torch.zeros((0,), dtype=torch.bool),
        "pairwise_distance_is_angle": torch.zeros((0,), dtype=torch.bool),
        "pairwise_distance_upper_bound": torch.zeros((0,), dtype=torch.float32),
        "pairwise_distance_lower_bound": torch.zeros((0,), dtype=torch.float32),
    }

    tfg_repro = {}
    for seq_name, draw_x_first in (("fixed_input_sec162", False), ("randn_input_sec165", True)):
        t_hat = torch.tensor([2.0], dtype=torch.float32)
        c_tau = torch.tensor(1.0, dtype=torch.float32)
        eta = 1.5

        # Base Euler (0 extra draws)
        torch.manual_seed(162)
        x_in = torch.randn((1, 4, 3), dtype=torch.float32) if draw_x_first else torch.zeros((1, 4, 3), dtype=torch.float32)
        x_next_base = x_in + eta * (c_tau - t_hat)[..., None, None] * ((x_in - _dummy_denoise(x_in, t_hat)) / t_hat[..., None, None])
        next_noise_base = torch.randn((1, 4, 3), dtype=torch.float32)

        # Base Euler + EXACT 1 extra randn_like((1,4,3)) draw
        torch.manual_seed(162)
        x_in_1 = torch.randn((1, 4, 3), dtype=torch.float32) if draw_x_first else torch.zeros((1, 4, 3), dtype=torch.float32)
        _ = torch.randn_like(x_in_1)
        rng_after_1draw = torch.get_rng_state().clone()
        next_noise_1draw = torch.randn((1, 4, 3), dtype=torch.float32)

        # Stock TFGEngine.step
        torch.manual_seed(162)
        x_in_tfg = torch.randn((1, 4, 3), dtype=torch.float32) if draw_x_first else torch.zeros((1, 4, 3), dtype=torch.float32)
        tfg_eng = ptx_tfg_eng.TFGEngine(parsed_cfg, device=torch.device("cpu"), dtype=torch.float32)
        x_next_tfg = tfg_eng.step(
            _dummy_denoise, x=x_in_tfg, t_hat=t_hat, input_feature_dict=dummy_tfg_feats,
            s_inputs=None, s_trunk=None, z_trunk=None, pair_z=None, p_lm=None, c_l=None,
            chunk_size=None, inplace_safe=False, enable_efficient_fusion=False,
            c_tau=c_tau, step_i=0, num_diffusion_steps=5, step_scale_eta=eta,
        )
        rng_after_tfg = torch.get_rng_state().clone()
        next_noise_tfg = torch.randn((1, 4, 3), dtype=torch.float32)

        step_diff = float((x_next_tfg - x_next_base).abs().max().item())
        drift_vs_base = float((next_noise_tfg - next_noise_base).abs().max().item())
        diff_vs_1extra = float((next_noise_tfg - next_noise_1draw).abs().max().item())
        exact_1_rng_state = bool(rng_after_tfg.numpy().tobytes() == rng_after_1draw.numpy().tobytes())
        _require(step_diff == 0.0 and exact_1_rng_state and diff_vs_1extra == 0.0, f"Exact 1-extra-draw repro failed on {seq_name}")
        tfg_repro[seq_name] = {
            "single_step_output_max_abs_diff": step_diff,
            "next_noise_max_abs_diff_vs_base": drift_vs_base,
            "next_noise_max_abs_diff_vs_1_extra_draw": diff_vs_1extra,
            "exact_one_extra_randn_like_rng_state_match": exact_1_rng_state,
        }
    _require(abs(tfg_repro["fixed_input_sec162"]["next_noise_max_abs_diff_vs_base"] - 2.707973) < 1e-4, "2.707973 mismatch")
    _require(abs(tfg_repro["randn_input_sec165"]["next_noise_max_abs_diff_vs_base"] - 4.428126) < 1e-4, "4.428126 mismatch")

    # 2. Independent reference Base Euler (WITH centre_random_augmentation!) vs StepIndexedDirectX0Sampler(mu=0)
    schedule = torch.tensor([10.0, 4.0, 1.5, 0.4, 0.0], dtype=torch.float64)
    tape = build_explicit_step_indexed_tape("u", batch_shape=(2,), n_samples=3, n_atoms=5, n_steps=4, dtype=torch.float64)

    def _base_denoise(x_noisy, t_hat_noise_level):
        return 0.7 * x_noisy + 0.1 * t_hat_noise_level[..., None, None]

    ref_base = reference_base_euler_rollout(
        _base_denoise, schedule, tape, step_scale_eta=1.5, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003, dtype=torch.float64
    )
    wrap_mu0_c3 = step_indexed_direct_x0_sampler(
        _base_denoise, schedule, tape, step_scale_eta=1.5, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
        mu=0.0, inner_steps=5, potential_energy_and_grad_fn=lambda x, s: (torch.zeros(x.shape[:-2]), torch.ones_like(x)),
        dtype=torch.float64, sample_chunk_size=3,
    )
    wrap_mu0_c2 = step_indexed_direct_x0_sampler(
        _base_denoise, schedule, tape, step_scale_eta=1.5, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
        mu=0.0, inner_steps=5, potential_energy_and_grad_fn=lambda x, s: (torch.zeros(x.shape[:-2]), torch.ones_like(x)),
        dtype=torch.float64, sample_chunk_size=2,
    )

    def _check_full_byte_parity(ref: Dict[str, Any], cand: Dict[str, Any], expected_calls: int) -> List[Dict[str, Any]]:
        _require(cand["denoiser_calls"] == expected_calls, f"Denoiser calls {cand['denoiser_calls']} != {expected_calls}")
        _require(ref["init_coords"].numpy().tobytes() == cand["init_coords"].numpy().tobytes(), "init_coords byte mismatch")
        rows = []
        for sr, sc in zip(ref["step_records"], cand["step_records"]):
            flds = {}
            for k in ("x_aug", "x_noisy", "t_hat", "x0_out", "x_next"):
                eq = (
                    sr[k].shape == sc[k].shape
                    and sr[k].dtype == sc[k].dtype
                    and bool(torch.isfinite(sc[k]).all().item())
                    and sr[k].numpy().tobytes() == sc[k].numpy().tobytes()
                )
                _require(eq, f"Byte parity failed on {k} at step {sr['step_i']}")
                flds[f"{k}_bytes_eq"] = eq
            rows.append({"step_i": sr["step_i"], **flds})
        return rows

    parity_vs_ref_c3 = _check_full_byte_parity(ref_base, wrap_mu0_c3, expected_calls=4)
    parity_vs_ref_c2 = _check_full_byte_parity(ref_base, wrap_mu0_c2, expected_calls=8)

    # 3. Active non-zero mu>0: (a) isolated single-step propagation identity AND (b) continuous 4-step trajectory
    const_grad_e = -(torch.arange(2 * 3 * 5 * 3, dtype=torch.float64).reshape(2, 3, 5, 3) * 0.01 - 0.3)
    mu_val, inner_k, eta_val = 0.25, 3, 1.5
    single_step_prop = []
    for step_idx in range(4):
        sub_sched = schedule[step_idx : step_idx + 2]
        sub_tape = build_explicit_step_indexed_tape(f"prop_{step_idx}", (2,), 3, 5, 1, dtype=torch.float64)
        r0 = reference_base_euler_rollout(_base_denoise, sub_sched, sub_tape, eta_val, 0.4, 0.2, 1.003, dtype=torch.float64)
        r1 = step_indexed_direct_x0_sampler(
            _base_denoise, sub_sched, sub_tape, eta_val, 0.4, 0.2, 1.003,
            mu=mu_val, inner_steps=inner_k,
            potential_energy_and_grad_fn=lambda x, s: (torch.zeros(x.shape[:-2], dtype=x.dtype), const_grad_e),
            dtype=torch.float64,
        )
        c_tau_v = r1["step_records"][0]["c_tau"]
        t_hat_v = r1["step_records"][0]["t_hat_scalar"]
        delta_x0 = -mu_val * inner_k * const_grad_e  # exact descent step
        exp_dx = eta_val * (1.0 - c_tau_v / t_hat_v) * delta_x0
        act_dx = r1["x_final"] - r0["x_final"]
        err = float((act_dx - exp_dx).abs().max().item())
        _require(float(act_dx.norm().item()) > 0.1 and err <= 1e-12 and not r1["grad_enabled_in_denoiser_any"], f"Single-step prop fail {step_idx}")
        single_step_prop.append({
            "step_i": step_idx, "c_tau": c_tau_v, "t_hat": t_hat_v,
            "is_last_step_ctau_zero": bool(c_tau_v == 0.0),
            "max_abs_err": err, "actual_dx_l2_norm": float(act_dx.norm().item()),
        })

    # Continuous 4-step trajectory (chained x_l through augmentation + churn + denoiser + guidance)
    cont_mu = step_indexed_direct_x0_sampler(
        _base_denoise, schedule, tape, eta_val, 0.4, 0.2, 1.003,
        mu=0.1, inner_steps=2,
        potential_energy_and_grad_fn=lambda x, s: (torch.zeros(x.shape[:-2], dtype=x.dtype), const_grad_e),
        dtype=torch.float64, sample_chunk_size=3,
    )
    cont_step_diffs = []
    for s_i, (rb, rm) in enumerate(zip(ref_base["step_records"], cont_mu["step_records"])):
        # On step 0, x_aug and x_noisy match Base exactly; from step 1 onward, chained x_l diverges cleanly!
        d_next = float((rm["x_next"] - rb["x_next"]).norm().item())
        d_aug = float((rm["x_aug"] - rb["x_aug"]).norm().item())
        _require(d_next > 0.1, f"Continuous trajectory produced zero divergence at step {s_i}")
        if s_i == 0:
            _require(d_aug == 0.0, "Step 0 x_aug should match Base before first guidance update")
        else:
            _require(d_aug > 0.05, f"Step {s_i} x_aug failed to carry chained trajectory update")
        cont_step_diffs.append({"step_i": s_i, "x_aug_diff_l2_vs_base": d_aug, "x_next_diff_l2_vs_base": d_next})

    # 4. End-to-End Wired Real Potential -> Real Sampler Sign Convention Verification (Codex #1 §166.3.2)
    # (a) Exact 2-point single-step descent & wrong-sign ascent counterexample matching Codex #1 probe166:
    # Pair distance d=22, upper=18, r=4, Cauchy k=2, delta=4 -> E = 0.5*2*4*ln(1+1) = 4*ln(2) = 2.772588722239781!
    c_2pt = torch.tensor([[[[0.0, 0.0, 0.0], [22.0, 0.0, 0.0]]]], dtype=torch.float64)  # [1, 1, 2, 3]
    p_2pt = torch.tensor([[0], [1]], dtype=torch.long)
    u_2pt = torch.tensor([0], dtype=torch.long)
    ub_2pt = torch.tensor([18.0], dtype=torch.float64)
    sched_last = torch.tensor([1.0, 0.0], dtype=torch.float64)
    tape_id = {
        "init_noise": c_2pt.clone(),
        "steps": [{
            "aug_rot": torch.eye(3, dtype=torch.float64).reshape(1, 1, 3, 3),
            "aug_trans": torch.zeros((1, 1, 3), dtype=torch.float64),
            "churn_noise": torch.zeros_like(c_2pt),
        }],
    }
    def _id_denoise(x_noisy, t_hat_noise_level):
        return x_noisy.clone()

    def _real_2pt_pot(x0, step_i):
        e, g, _ = lse_contact_energy_and_grad(x0, p_2pt, u_2pt, ub_2pt, 2.0, variant="cauchy", k=2.0, delta=4.0)
        return e, g

    def _wrong_sign_2pt_pot(x0, step_i):
        e, g, _ = lse_contact_energy_and_grad(x0, p_2pt, u_2pt, ub_2pt, 2.0, variant="cauchy", k=2.0, delta=4.0)
        return e, -g  # intentionally flipped so sampler adds +mu*grad_E!

    out_2pt_base = step_indexed_direct_x0_sampler(_id_denoise, sched_last, tape_id, 1.0, 0.0, 1.0, 1.0, mu=0.0, inner_steps=1, potential_energy_and_grad_fn=_real_2pt_pot, dtype=torch.float64)
    out_2pt_desc = step_indexed_direct_x0_sampler(_id_denoise, sched_last, tape_id, 1.0, 0.0, 1.0, 1.0, mu=0.1, inner_steps=1, potential_energy_and_grad_fn=_real_2pt_pot, dtype=torch.float64)
    out_2pt_asc = step_indexed_direct_x0_sampler(_id_denoise, sched_last, tape_id, 1.0, 0.0, 1.0, 1.0, mu=0.1, inner_steps=1, potential_energy_and_grad_fn=_wrong_sign_2pt_pot, dtype=torch.float64)
    E_2pt_base = float(_real_2pt_pot(out_2pt_base["x_final"], 0)[0].item())
    E_2pt_desc = float(_real_2pt_pot(out_2pt_desc["x_final"], 0)[0].item())
    E_2pt_asc = float(_real_2pt_pot(out_2pt_asc["x_final"], 0)[0].item())
    _require(abs(E_2pt_base - 2.772588722239781) <= 1e-10, f"E_2pt_base={E_2pt_base}")
    _require(abs(E_2pt_desc - 2.5726752430) < 1e-7 and E_2pt_desc < E_2pt_base, f"E_2pt_desc={E_2pt_desc}")
    _require(abs(E_2pt_asc - 2.9725084515) < 1e-7 and E_2pt_asc > E_2pt_base, f"E_2pt_asc={E_2pt_asc}")

    # (b) Batched [batch=2, sample=3, atom=6, 3] with independent group mask & zero-arm byte parity
    tape_b = build_explicit_step_indexed_tape("wired_batched", (2,), 3, 6, 3, dtype=torch.float64)
    sched_b = torch.tensor([8.0, 3.0, 1.0, 0.0], dtype=torch.float64)
    p_b = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)
    u_b = torch.tensor([0, 1, 2], dtype=torch.long)
    ub_b = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)
    mask_b = torch.tensor([True, True, False], dtype=torch.bool)  # group 2 (atoms 2,5) masked out!

    def _batched_pot(x0, step_i):
        e, g, _ = lse_contact_energy_and_grad(x0, p_b, u_b, ub_b, 2.0, variant="cauchy", k=2.0, delta=4.0, active_mask=mask_b)
        return e, g

    wb_ref = reference_base_euler_rollout(_base_denoise, sched_b, tape_b, 1.0, 0.4, 0.2, 1.003, dtype=torch.float64)
    wb_zero = step_indexed_direct_x0_sampler(_base_denoise, sched_b, tape_b, 1.0, 0.4, 0.2, 1.003, mu=0.0, inner_steps=2, potential_energy_and_grad_fn=_batched_pot, dtype=torch.float64)
    wb_act = step_indexed_direct_x0_sampler(_base_denoise, sched_b, tape_b, 1.0, 0.4, 0.2, 1.003, mu=0.3, inner_steps=2, potential_energy_and_grad_fn=_batched_pot, dtype=torch.float64)
    _require(wb_ref["x_final"].numpy().tobytes() == wb_zero["x_final"].numpy().tobytes(), "Batched wired zero-arm byte parity fail")
    # Masked atoms 2 and 5 received ZERO guidance delta across all steps
    masked_atom_delta = max(float(rec["delta_x0_total"][..., [2, 5], :].abs().max().item()) for rec in wb_act["step_records"])
    _require(masked_atom_delta == 0.0, f"Masked atoms got non-zero delta={masked_atom_delta}")
    E_b_zero = _batched_pot(wb_zero["x_final"], 2)[0]
    E_b_act = _batched_pot(wb_act["x_final"], 2)[0]
    _require(bool((E_b_act < E_b_zero).all().item()), f"Batched wired guidance failed to lower energy on all (2,3) items: {E_b_act} vs {E_b_zero}")

    return {
        "upstream_tfg_extra_randn_like_repro_both_sequences": tfg_repro,
        "independent_base_euler_with_augmentation_vs_mu0_wrapper": {
            "batch_shape": [2], "n_samples": 3, "n_atoms": 5, "n_steps": 4,
            "includes_centre_random_augmentation": True,
            "chunk3_vs_independent_ref_all_fields_bytes_identical": True,
            "chunk2_vs_independent_ref_all_fields_bytes_identical": True,
            "ref_denoiser_calls": ref_base["denoiser_calls"],
            "chunk3_denoiser_calls": wrap_mu0_c3["denoiser_calls"],
            "chunk2_denoiser_calls": wrap_mu0_c2["denoiser_calls"],
            "per_step_chunk3": parity_vs_ref_c3,
            "per_step_chunk2": parity_vs_ref_c2,
        },
        "active_nonzero_mu_single_step_and_continuous_trajectory": {
            "single_step_propagation_fp64": single_step_prop,
            "continuous_4step_chained_trajectory_vs_base": cont_step_diffs,
            "grad_enabled_in_denoiser_any": cont_mu["grad_enabled_in_denoiser_any"],
        },
        "wired_real_potential_sign_convention_audit": {
            "interface_sign_convention": "potential_fn returns (E, +grad_E); sampler applies x0_ref <- x0_ref - mu * grad_E = x0_ref + mu * grad_log_p",
            "two_point_single_step_eta1_mu0p1": {
                "E_base": E_2pt_base,
                "E_correct_minus_gradE_descent": E_2pt_desc,
                "E_wrong_plus_gradE_ascent_counterexample": E_2pt_asc,
                "descent_verified": True,
                "wrong_sign_ascent_counterexample_verified": True,
            },
            "batched_2x3x6x3_independent_group_mask": {
                "zero_arm_vs_ref_bytes_identical": True,
                "masked_atoms_max_delta": masked_atom_delta,
                "mean_E_zero_arm": float(E_b_zero.mean().item()),
                "mean_E_guided_arm": float(E_b_act.mean().item()),
                "all_6_batch_sample_items_strictly_decreased": True,
            },
        },
        "part_0b1_pass": True,
    }


def _boltzmann_softmin_energy_and_grad(
    coords: torch.Tensor, pair_index: torch.Tensor, union_index: torch.Tensor, upper_bounds: torch.Tensor, union_lambda: float, sign_bug: bool
) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    i_idx, j_idx = pair_index[0], pair_index[1]
    diff = coords[i_idx] - coords[j_idx]
    dists = torch.sqrt((diff ** 2).sum(dim=-1))
    unit_vec = diff / torch.clamp(dists, min=1e-12).unsqueeze(-1)
    e, de_dr = _pair_excess_and_deriv(dists, upper_bounds, variant="linear", k=1.0)
    uniq = torch.unique(union_index, sorted=True)
    total_E = torch.zeros((), dtype=coords.dtype)
    eff_w = torch.zeros_like(e)
    for gv in uniq.tolist():
        gm = union_index == gv
        eg = e[gm]
        s = torch.softmax(-union_lambda * eg, dim=0)
        f = (eg * s).sum()
        total_E = total_E + f
        sgn = +1.0 if sign_bug else -1.0
        eff_w[gm] = s * (1.0 + sgn * union_lambda * (eg - f))
    coeff = (eff_w * de_dr).unsqueeze(-1) * unit_vec
    grad = torch.zeros_like(coords)
    grad.index_add_(0, i_idx, coeff)
    grad.index_add_(0, j_idx, -coeff)
    return total_E, grad, [float(x) for x in eff_w.tolist()]


def _central_fd_grad(energy_fn: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor, h: float) -> torch.Tensor:
    g = torch.zeros_like(coords)
    for i in range(coords.shape[0]):
        for j in range(3):
            cp = coords.clone(); cm = coords.clone()
            cp[i, j] += h; cm[i, j] -= h
            g[i, j] = (energy_fn(cp) - energy_fn(cm)) / (2.0 * h)
    return g


def run_part_0b2_potentials_copy_outlier_geom() -> Dict[str, Any]:
    # 1. Stock boltz 2.2.1 ContactPotentital sign bug & True Boltzmann negative-weight repro
    lam_ref = 2.151531370959961
    c_two_f64 = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [-21.0, 0.0, 0.0]], dtype=torch.float64)
    p_two = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    u_two = torch.tensor([0, 0], dtype=torch.long)
    ub_two = torch.tensor([18.0, 18.0], dtype=torch.float64)

    cp_stock = boltz_pot.ContactPotentital()
    feats_two_f32 = {
        "contact_pair_index": p_two.unsqueeze(0), "contact_union_index": u_two.unsqueeze(0),
        "contact_negation_mask": torch.ones((1, 2), dtype=torch.bool), "contact_thresholds": ub_two.float().unsqueeze(0),
    }
    g_stock_f32 = cp_stock.compute_gradient(c_two_f64.float().unsqueeze(0), feats_two_f32, {"union_lambda": lam_ref})[0]
    _, g_true_b_f64, w_true_b = _boltzmann_softmin_energy_and_grad(c_two_f64, p_two, u_two, ub_two, lam_ref, sign_bug=False)
    _, _, w_bug = _boltzmann_softmin_energy_and_grad(c_two_f64, p_two, u_two, ub_two, lam_ref, sign_bug=True)
    fd_true_b = _central_fd_grad(lambda c: _boltzmann_softmin_energy_and_grad(c, p_two, u_two, ub_two, lam_ref, False)[0], c_two_f64, h=1e-6)
    stock_vs_fd_err = float((g_stock_f32.double() - fd_true_b).abs().max().item())
    true_b_vs_fd_err = float((g_true_b_f64 - fd_true_b).abs().max().item())
    _require(abs(stock_vs_fd_err - 0.80323559) < 1e-4 and true_b_vs_fd_err <= 1e-6, "ContactPotentital repro fail")

    # 2. LogSumExp FP64 multi-lambda FD, conservation, SE(3), permutation, exact finite-lambda, FP32 extremes, edge cases
    rng = np.random.default_rng(404)
    c_gen = torch.tensor(rng.normal(scale=12.0, size=(8, 3)), dtype=torch.float64)
    p_gen = torch.tensor([[0, 0, 1, 2, 0], [3, 4, 5, 6, 7]], dtype=torch.long)
    u_gen = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    ub_gen = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float64)
    for k_idx in range(p_gen.shape[1]):
        if float((c_gen[p_gen[0, k_idx]] - c_gen[p_gen[1, k_idx]]).norm().item()) <= 3.0:
            c_gen[p_gen[1, k_idx]] += torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64)

    lse_fd_by_lam = {}
    for lam_v in (0.0, 1e-6, 0.5, 2.0, 8.0):
        E_lse, G_lse, meta_lse = lse_contact_energy_and_grad(c_gen, p_gen, u_gen, ub_gen, lam_v, variant="linear", k=1.0)
        fd_errs = {}
        for h in (1e-5, 1e-6, 1e-7):
            fd_g = _central_fd_grad(lambda c: lse_contact_energy_and_grad(c, p_gen, u_gen, ub_gen, lam_v, variant="linear", k=1.0)[0], c_gen, h=h)
            err = float((G_lse - fd_g).abs().max().item())
            fd_errs[f"h_{h:.0e}"] = err
            _require(err <= 1e-6, f"LSE FD fail lam={lam_v} h={h} err={err}")
        net_force = float(G_lse.sum(dim=0).norm().item())
        pivot = torch.tensor([3.1, -2.4, 5.7], dtype=torch.float64)
        net_torque_pivot = float(torch.linalg.cross(c_gen - pivot, G_lse, dim=-1).sum(dim=0).norm().item())
        _require(net_force <= 1e-12 and net_torque_pivot <= 1e-12 and meta_lse["min_weight"] >= 0.0, "Conservation/nonneg fail")
        lse_fd_by_lam[f"lam_{lam_v}"] = {
            "energy": float(E_lse.item()), "fd_max_abs_err": fd_errs,
            "net_force_norm": net_force, "total_system_net_torque_pivot": net_torque_pivot, "min_weight_nonneg": meta_lse["min_weight"],
        }

    # Exact finite-lambda e=(0,10)
    c_0_10 = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [28.0, 0.0, 0.0]], dtype=torch.float64)
    p_0_10 = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    u_0_10 = torch.tensor([0, 0], dtype=torch.long)
    ub_0_10 = torch.tensor([18.0, 18.0], dtype=torch.float64)
    finite_lam_e010 = {}
    for lv in (0.0, 1e-4, 0.1, 2.0):
        ev, gv, mv = lse_contact_energy_and_grad(c_0_10, p_0_10, u_0_10, ub_0_10, lv)
        exact_v = 5.0 if lv == 0.0 else (math.log(2.0) - math.log1p(math.exp(-10.0 * lv))) / lv
        err_v = abs(float(ev.item()) - exact_v)
        _require(err_v <= 1e-12, f"e=(0,10) lam={lv} err={err_v}")
        finite_lam_e010[f"lam_{lv}"] = {"computed_E": float(ev.item()), "exact_formula_E": exact_v, "abs_err": err_v}

    # Non-finite coordinates AND non-finite thresholds (NaN, +Inf) rejected; FP32 vs FP64 extreme-value boundary audit
    nan_bound_rej = False
    inf_bound_rej = False
    try:
        lse_contact_energy_and_grad(c_0_10, p_0_10, u_0_10, torch.tensor([18.0, float("nan")], dtype=torch.float64), 2.0)
    except ValueError:
        nan_bound_rej = True
    try:
        lse_contact_energy_and_grad(c_0_10, p_0_10, u_0_10, torch.tensor([18.0, float("inf")], dtype=torch.float64), 2.0)
    except ValueError:
        inf_bound_rej = True
    _require(nan_bound_rej and inf_bound_rej, "Non-finite threshold rejection failed")

    # FP32 vs FP64 extremes: disclose explicitly where FP32 weights underflow to 0 while energy remains finite!
    fp32_extremes = {}
    for lbl, e_pair, lv in (
        ("e_60_61_lam8", (60.0, 61.0), 8.0),
        ("e_100_120_lam8_fp32_underflow_pair2", (100.0, 120.0), 8.0),  # -8*20=-160 -> exp(-160)=0 in FP32!
        ("e_1e4_1e4p1_lam1", (10000.0, 10001.0), 1.0),
    ):
        c_ex = torch.tensor([[0.0, 0.0, 0.0], [18.0 + e_pair[0], 0.0, 0.0], [18.0 + e_pair[1], 0.0, 0.0]], dtype=torch.float64)
        e64, g64, m64 = lse_contact_energy_and_grad(c_ex, p_0_10, u_0_10, ub_0_10, lv)
        e32, g32, m32 = lse_contact_energy_and_grad(c_ex.float(), p_0_10, u_0_10, ub_0_10.float(), lv)
        _require(torch.isfinite(e64).item() and torch.isfinite(g64).all().item() and torch.isfinite(e32).item() and torch.isfinite(g32).all().item(), f"Non-finite extreme {lbl}")
        fp32_extremes[lbl] = {
            "E_fp64": float(e64.item()), "E_fp32": float(e32.item()),
            "weights_fp64": m64["weights"], "weights_fp32": m32["weights"],
            "fp32_second_weight_underflowed_to_zero": bool(m32["weights"][1] == 0.0),
            "all_finite": True,
        }
    _require(fp32_extremes["e_100_120_lam8_fp32_underflow_pair2"]["fp32_second_weight_underflowed_to_zero"], "Expected FP32 second-weight underflow at exp(-160)")

    # 3. Copy-Assignment, Local vs Full Duplication, Deduplication/Weighting Restoration & Whole-Copy Masking (Codex #1 §166.3.3)
    c_copy = torch.tensor([
        [0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [48.0, 0.0, 0.0], [48.0, 10.0, 0.0], [18.0, 0.0, 0.0], [30.0, 10.0, 0.0],
    ], dtype=torch.float64)
    p_copy = torch.tensor([[0, 2, 1, 3], [4, 4, 5, 5]], dtype=torch.long)
    ub_copy = torch.tensor([18.0, 18.0, 18.0, 18.0], dtype=torch.float64)
    E_per_rest, G_per_rest, _ = lse_contact_energy_and_grad(c_copy, p_copy, torch.tensor([0, 0, 1, 1]), ub_copy, 2.0)
    E_pkt_A = float(lse_contact_energy_and_grad(c_copy, p_copy[:, [0, 2]], torch.tensor([0, 1]), ub_copy[:2], 2.0)[0].item())
    E_pkt_B = float(lse_contact_energy_and_grad(c_copy, p_copy[:, [1, 3]], torch.tensor([0, 1]), ub_copy[:2], 2.0)[0].item())
    ep_t = torch.tensor([E_pkt_A, E_pkt_B], dtype=torch.float64)
    E_whole_pkt = float((ep_t.min() - torch.log1p(torch.expm1(-2.0 * (ep_t - ep_t.min())).mean()) / 2.0).item())
    E_both_copies, _, _ = lse_contact_energy_and_grad(c_copy, p_copy, torch.tensor([0, 1, 2, 3]), ub_copy, 2.0)
    _require(abs(float(E_per_rest.item()) - math.log(2.0)) < 1e-6 and abs(E_whole_pkt - 12.0) <= 1e-12 and abs(float(E_both_copies.item()) - 24.0) <= 1e-12, "Copy scalar matrix fail")

    # Local duplication of candidate B (0, 12) vs (0, 12, 12) -> shifts energy; explicit prior weights [1.0, 0.5, 0.5] OR dedup restores exact energy!
    p_orig_r0 = p_copy[:, :2]
    p_full_rep = torch.cat([p_orig_r0, p_orig_r0], dim=1)
    p_local_dup = torch.tensor([[0, 2, 2], [4, 4, 4]], dtype=torch.long)
    E_r0_base, _, _ = lse_contact_energy_and_grad(c_copy, p_orig_r0, torch.zeros(2, dtype=torch.long), torch.full((2,), 18.0, dtype=torch.float64), 0.1)
    E_r0_full_rep, _, _ = lse_contact_energy_and_grad(c_copy, p_full_rep, torch.zeros(4, dtype=torch.long), torch.full((4,), 18.0, dtype=torch.float64), 0.1)
    E_r0_local_dup, _, _ = lse_contact_energy_and_grad(c_copy, p_local_dup, torch.zeros(3, dtype=torch.long), torch.full((3,), 18.0, dtype=torch.float64), 0.1)
    E_r0_reweighted, _, _ = lse_contact_energy_and_grad(
        c_copy, p_local_dup, torch.zeros(3, dtype=torch.long), torch.full((3,), 18.0, dtype=torch.float64), 0.1,
        pair_weights=torch.tensor([1.0, 0.5, 0.5], dtype=torch.float64),
    )
    # Explicit deduplication of pair_index restores exact base
    uniq_cols = torch.unique(p_local_dup, dim=1)
    E_r0_dedup, _, _ = lse_contact_energy_and_grad(c_copy, uniq_cols, torch.zeros(uniq_cols.shape[1], dtype=torch.long), torch.full((uniq_cols.shape[1],), 18.0, dtype=torch.float64), 0.1)
    _require(abs(float(E_r0_full_rep.item()) - float(E_r0_base.item())) <= 1e-12, "Full-group replication invariance fail")
    _require(abs(float(E_r0_local_dup.item()) - float(E_r0_base.item())) > 1.0, "Local duplication must shift energy when unadjusted")
    _require(abs(float(E_r0_reweighted.item()) - float(E_r0_base.item())) <= 1e-12, "Prior reweighting restoration fail")
    _require(abs(float(E_r0_dedup.item()) - float(E_r0_base.item())) <= 1e-12, "Deduplication restoration fail")

    # Whole-copy mask excluding ALL pairs touching copy B (atoms 2 and 3) across BOTH restraints r0 and r1
    mask_copy_A_only = torch.tensor([True, False, True, False], dtype=torch.bool)
    E_mask_B, G_mask_B, _ = lse_contact_energy_and_grad(c_copy, p_copy, torch.tensor([0, 0, 1, 1]), ub_copy, 2.0, active_mask=mask_copy_A_only)
    copy_B_grad_norm = float(G_mask_B[[2, 3]].abs().max().item())
    _require(abs(float(E_mask_B.item()) - 12.0) <= 1e-12 and copy_B_grad_norm == 0.0, f"Whole-copy B mask fail: E={E_mask_B.item()}, gB={copy_B_grad_norm}")

    # 4. Matched-Slope Outlier Matrix WITH Non-Collinear Lever Arms & All-5-Slot Local Gradients/Torques (Codex #1 §166.3.3)
    r_star, g_star, delta_c = 4.0, 1.0, 4.0
    aligned_params = {
        "linear": {"k": g_star, "delta": delta_c},
        "huber": {"k": g_star / min(r_star / delta_c, 1.0), "delta": delta_c},
        "cauchy": {"k": g_star * (1.0 + (r_star / delta_c) ** 2) / (r_star / delta_c), "delta": delta_c},
    }
    pivot_out = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    base_prot = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [-5.0, 0.0, 0.0], [0.0, -5.0, 0.0], [3.0, 4.0, 1.0]], dtype=torch.float64)
    # Non-collinear tangential+radial directions so EVERY slot has strictly non-zero lever arm & torque about pivot!
    dirs5_raw = torch.tensor([[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [-0.8, -0.6, 0.0], [0.6, -0.8, 0.0], [-0.6, 0.8, 0.2]], dtype=torch.float64)
    dirs5 = dirs5_raw / dirs5_raw.norm(dim=-1, keepdim=True)
    p_5 = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=torch.long)
    u_5 = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    ub_5 = torch.full((5,), 18.0, dtype=torch.float64)

    outlier_matrix: Dict[str, Any] = {}
    for vname, vp in aligned_params.items():
        rot_details = []
        rot_energies = []
        for fp_slot in range(5):
            dl = [22.0] * 5
            dl[fp_slot] = 38.0
            rna_pos = base_prot + dirs5 * torch.tensor(dl, dtype=torch.float64).unsqueeze(-1)
            coords10 = torch.cat([base_prot, rna_pos], dim=0)
            E_tot, G_tot, _ = lse_contact_energy_and_grad(coords10, p_5, u_5, ub_5, 2.0, variant=vname, k=vp["k"], delta=vp["delta"])
            per_slot_g = [float(G_tot[5 + i].norm().item()) for i in range(5)]
            per_slot_tau = [float(torch.linalg.cross(coords10[5 + i] - pivot_out, G_tot[5 + i], dim=-1).norm().item()) for i in range(5)]
            _require(all(t > 0.5 for t in per_slot_tau), f"Zero/collinear torque detected in {vname} fp_slot={fp_slot}: {per_slot_tau}")
            rot_energies.append(float(E_tot.item()))
            rot_details.append({
                "fp_slot": fp_slot, "total_energy": float(E_tot.item()),
                "fp_slot_grad_norm": per_slot_g[fp_slot], "fp_slot_local_torque": per_slot_tau[fp_slot],
                "other4_mean_grad_norm": float(np.mean([per_slot_g[i] for i in range(5) if i != fp_slot])),
                "other4_mean_local_torque": float(np.mean([per_slot_tau[i] for i in range(5) if i != fp_slot])),
            })
        spread = float(max(rot_energies) - min(rot_energies))
        _require(spread <= 1e-12, f"5-slot rotation energy spread > 1e-12 in {vname}")
        outlier_matrix[vname] = {"rotation_5slot_energy_spread": spread, "per_fp_slot_noncollinear_details": rot_details}
    _require(outlier_matrix["cauchy"]["per_fp_slot_noncollinear_details"][0]["fp_slot_grad_norm"] < 0.5 * outlier_matrix["linear"]["per_fp_slot_noncollinear_details"][0]["fp_slot_grad_norm"], "Cauchy attenuation fail")

    # 5. Atom-Level Stereochemical Negative Fixtures (2 distinct chiral centers + 5-ring & 6-ring + clash assertions!)
    def _signed_tet_vol(a, b, c, d):
        return float(np.dot(b - a, np.cross(c - a, d - a)) / 6.0)

    def _segment_intersects_planar_polygon(p0, p1, poly_pts):
        center = poly_pts.mean(axis=0)
        normal = np.cross(poly_pts[1] - poly_pts[0], poly_pts[2] - poly_pts[0])
        normal = normal / np.linalg.norm(normal)
        d0 = float(np.dot(p0 - center, normal))
        d1 = float(np.dot(p1 - center, normal))
        if d0 * d1 >= 0.0:
            return False
        hit = p0 + (d0 / (d0 - d1)) * (p1 - p0)
        n_v = len(poly_pts)
        signs = [float(np.dot(np.cross(poly_pts[(i + 1) % n_v] - poly_pts[i], hit - poly_pts[i]), normal)) for i in range(n_v)]
        return all(s >= -1e-9 for s in signs) or all(s <= 1e-9 for s in signs)

    # Chiral center 1: protein CA-like; Chiral center 2: RNA ribose C1'/C4'-like (asymmetric bond lengths)
    tet1_L = np.array([[0, 0, 0], [1.46, 0, 0], [0, 1.52, 0], [0, 0, 1.53]], dtype=np.float64)
    tet1_D = tet1_L.copy(); tet1_D[3, 2] *= -1.0
    tet1_0 = tet1_L.copy(); tet1_0[3, 2] = 0.0
    tet2_R = np.array([[0, 0, 0], [1.42, 0.2, 0], [-0.3, 1.51, 0.1], [0.2, 0.1, 1.48]], dtype=np.float64)
    tet2_S = tet2_R.copy(); tet2_S[3, 2] *= -1.0
    v1L, v1D, v10 = _signed_tet_vol(*tet1_L), _signed_tet_vol(*tet1_D), _signed_tet_vol(*tet1_0)
    v2R, v2S = _signed_tet_vol(*tet2_R), _signed_tet_vol(*tet2_S)
    _require(v1L * v1D < 0 and abs(v10) <= 1e-12 and v2R * v2S < 0, "Dual chiral fixture fail")

    # 6-ring (phenyl/base) AND 5-ring (ribose/proline pentagon) piercing
    hex_ang = np.linspace(0, 2 * math.pi, 6, endpoint=False)
    hex_ring = np.stack([1.4 * np.cos(hex_ang), 1.4 * np.sin(hex_ang), np.zeros(6)], axis=1)
    pent_ang = np.linspace(0, 2 * math.pi, 5, endpoint=False)
    pent_ring = np.stack([1.25 * np.cos(pent_ang), 1.25 * np.sin(pent_ang), np.zeros(5)], axis=1)
    h6_hit = _segment_intersects_planar_polygon(np.array([0.1, 0.1, -1.0]), np.array([0.1, 0.1, 1.0]), hex_ring)
    h6_miss = _segment_intersects_planar_polygon(np.array([3.0, 0.0, -1.0]), np.array([3.0, 0.0, 1.0]), hex_ring)
    h5_hit = _segment_intersects_planar_polygon(np.array([0.05, -0.05, -1.0]), np.array([0.05, -0.05, 1.0]), pent_ring)
    h5_miss = _segment_intersects_planar_polygon(np.array([2.5, 0.0, -1.0]), np.array([2.5, 0.0, 1.0]), pent_ring)
    _require(h6_hit and (not h6_miss) and h5_hit and (not h5_miss), "5-ring/6-ring piercing fail")

    # Clash detector + bounded synthetic update assertions (explicitly gated!)
    pts_pre = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.2, 0.0]], dtype=torch.float64)
    disp = torch.tensor([[-0.5, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=torch.float64)
    pts_post = pts_pre + disp
    pre_clashes = int((pts_pre[0] - pts_pre[1]).norm().item() < 1.5) + int((pts_pre[0] - pts_pre[2]).norm().item() < 1.5)
    post_clashes = int((pts_post[0] - pts_post[1]).norm().item() < 1.5) + int((pts_post[0] - pts_post[2]).norm().item() < 1.5)
    max_disp = float(disp.norm(dim=-1).max().item())
    all_fin = bool(torch.isfinite(pts_post).all().item())
    _require(pre_clashes == 2 and post_clashes == 0 and all_fin and max_disp <= 0.75, "Clash pre/post gate fail")

    return {
        "stock_boltz2_contact_sign_bug_expected_failure": {
            "stock_vs_true_fd_max_abs_err": stock_vs_fd_err, "stock_weights": w_bug, "expected_stock_bug_reproduced": True,
        },
        "true_boltzmann_softmin_same_energy_correct_derivative": {
            "true_vs_fd_max_abs_err": true_b_vs_fd_err, "true_weights": w_true_b, "farther_pair_negative_weight": bool(w_true_b[1] < 0.0),
        },
        "new_objective_logsumexp_contact_potential": {
            "fp64_multi_lambda_fd_conservation": lse_fd_by_lam,
            "exact_finite_lambda_e_0_10": finite_lam_e010,
            "nonfinite_threshold_rejected": {"nan": nan_bound_rej, "inf": inf_bound_rej},
            "fp32_vs_fp64_extreme_boundary_audit": fp32_extremes,
        },
        "copy_assignment_and_duplication_audit": {
            "scalar_matrix_lam2": {"per_restraint": float(E_per_rest.item()), "whole_packet": E_whole_pkt, "both_copies_separate": float(E_both_copies.item())},
            "duplication_and_restoration_lam0p1": {
                "base_E": float(E_r0_base.item()), "full_group_rep_E": float(E_r0_full_rep.item()),
                "local_dup_shifted_E": float(E_r0_local_dup.item()), "prior_reweighted_restored_E": float(E_r0_reweighted.item()),
                "deduplicated_restored_E": float(E_r0_dedup.item()),
            },
            "whole_copy_B_masked": {"E_copy_A_only": float(E_mask_B.item()), "copy_B_max_grad_norm": copy_B_grad_norm},
        },
        "matched_slope_noncollinear_outlier_matrix": outlier_matrix,
        "atom_level_stereochemical_negative_fixtures": {
            "chiral_center_1_protein_CA_like": {"vol_L": v1L, "vol_D": v1D, "vol_degenerate": v10},
            "chiral_center_2_rna_sugar_like": {"vol_R": v2R, "vol_S": v2S},
            "ring_6_piercing": {"hit": h6_hit, "miss_clean": not h6_miss},
            "ring_5_pentagon_piercing": {"hit": h5_hit, "miss_clean": not h5_miss},
            "steric_clash_detector_and_bounded_step_check": {
                "scope_note": "Synthetic clash detector & bounded displacement assertion only (NOT a learned relaxer).",
                "pre_clashes_lt_1p5A": pre_clashes, "post_clashes_lt_1p5A": post_clashes,
                "max_atom_displacement_A": max_disp, "update_all_finite": all_fin,
            },
        },
        "part_0b2_pass": True,
    }


# =============================================================================
# Part 0B-3: Boltz-2 Physical Stack, LIVE Non-Zero FK Guidance/Resampling,
#            and Boltz-2 MSA / Featurizer Audit (featurizerv2.py:433)
# =============================================================================

def _make_minimal_boltz_diffusion(num_sampling_steps: int, gamma_0: float, gamma_min: float, noise_scale: float) -> Tuple[boltz_diffv2.AtomDiffusion, Dict[str, Any]]:
    diff = boltz_diffv2.AtomDiffusion.__new__(boltz_diffv2.AtomDiffusion)
    torch.nn.Module.__init__(diff)
    diff.num_sampling_steps = num_sampling_steps
    diff.sigma_min = 0.0004
    diff.sigma_max = 160.0
    diff.sigma_data = 16.0
    diff.rho = 7.0
    diff.P_mean = -1.2
    diff.P_std = 1.5
    diff.gamma_0 = gamma_0
    diff.gamma_min = gamma_min
    diff.noise_scale = noise_scale
    diff.step_scale = 1.5
    diff.step_scale_random = None
    diff.coordinate_augmentation = False
    diff.coordinate_augmentation_inference = False
    diff.alignment_reverse_diff = False
    diff.synchronize_sigmas = False
    diff.use_inference_model_cache = False
    diff.score_model = torch.nn.Linear(1, 1)

    call_log: Dict[str, Any] = {"n_forward_calls": 0, "particle_forwards": 0, "chunk_sizes": []}

    def _fake_precond(atom_coords_noisy, t_hat, network_condition_kwargs):
        call_log["n_forward_calls"] += 1
        call_log["particle_forwards"] += int(atom_coords_noisy.shape[0])
        call_log["chunk_sizes"].append(int(atom_coords_noisy.shape[0]))
        return 0.8 * atom_coords_noisy

    diff.preconditioned_network_forward = _fake_precond  # type: ignore[assignment]
    return diff, call_log


class _SyntheticPairQuadPotential:
    """Minimal Boltz-compatible Potential for testing LIVE FK guidance + resampling inside real AtomDiffusion.sample.
    E(x) = 0.5 * ||x_0 - x_1||^2 (smooth, SE(3)-invariant, strictly non-zero grad, distinct across particles).
    """
    def __init__(self, trace: Dict[str, Any]) -> None:
        self.trace = trace

    def compute_parameters(self, steering_t: float) -> Dict[str, Any]:
        return {"resampling_weight": 1.0, "guidance_weight": 0.05, "guidance_interval": 1}

    def compute(self, coords: torch.Tensor, feats: Dict[str, Any], parameters: Dict[str, Any]) -> torch.Tensor:
        d = coords[:, 0, :] - coords[:, 1, :]
        e = 0.5 * (d ** 2).sum(dim=-1)
        self.trace["energies"].append(e.detach().clone())
        return e

    def compute_gradient(self, coords: torch.Tensor, feats: Dict[str, Any], parameters: Dict[str, Any]) -> torch.Tensor:
        g = torch.zeros_like(coords)
        d = coords[:, 0, :] - coords[:, 1, :]
        g[:, 0, :] = d
        g[:, 1, :] = -d
        self.trace["grad_norms"].append(float(g.norm().item()))
        return g


def _run_live_fk_reference_replay(
    sigmas: torch.Tensor,
    gammas: torch.Tensor,
    init_noise: torch.Tensor,
    step_rots: List[torch.Tensor],
    step_trs: List[torch.Tensor],
    step_eps_std: List[torch.Tensor],
    step_resample_draws: List[torch.Tensor],
    S: int,
    K: int,
    step_scale: float,
    noise_scale: float,
    fk_lambda: float,
    guidance_weight: float,
) -> Dict[str, Any]:
    """Independent reference implementation of diffusionv2.py L344-528 tracing energy_traj,
    rotated scaled_guidance_update, non-zero ll_difference, ancestor permutation, and final selection.
    """
    mult = S * K
    atom_coords = sigmas[0] * init_noise.clone()
    atom_coords_denoised = None
    energy_traj = torch.empty((mult, 0), dtype=torch.float32)
    scaled_guidance_update = torch.zeros_like(atom_coords)
    T = len(sigmas) - 1
    ll_diffs_per_step = []
    rot_sgu_norms = []
    ancestors_per_step = []

    for step_idx in range(T):
        sigma_tm = float(sigmas[step_idx].item())
        sigma_t = float(sigmas[step_idx + 1].item())
        gamma = float(gammas[step_idx + 1].item())
        R = step_rots[step_idx]
        tr = step_trs[step_idx]
        atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
        atom_coords = torch.einsum("bmd,bds->bms", atom_coords, R) + tr
        if atom_coords_denoised is not None:
            atom_coords_denoised = atom_coords_denoised - atom_coords_denoised.mean(dim=-2, keepdims=True)
            atom_coords_denoised = torch.einsum("bmd,bds->bms", atom_coords_denoised, R) + tr
        scaled_guidance_update = torch.einsum("bmd,bds->bms", scaled_guidance_update, R)
        rot_sgu_norms.append(float(scaled_guidance_update.norm().item()))

        t_hat = sigma_tm * (1.0 + gamma)
        noise_var = (noise_scale ** 2) * (t_hat ** 2 - sigma_tm ** 2)
        eps = math.sqrt(noise_var) * step_eps_std[step_idx]
        atom_coords_noisy = atom_coords + eps
        atom_coords_denoised = 0.8 * atom_coords_noisy

        # FK energy & ll_difference
        d = atom_coords_denoised[:, 0, :] - atom_coords_denoised[:, 1, :]
        energy = 0.5 * (d ** 2).sum(dim=-1)
        energy_traj = torch.cat((energy_traj, energy.unsqueeze(1)), dim=1)
        log_G = -energy if step_idx == 0 else (energy_traj[:, -2] - energy_traj[:, -1])
        if noise_var > 0:
            ll_diff = ((eps ** 2) - (eps + scaled_guidance_update) ** 2).sum(dim=(-1, -2)) / (2.0 * noise_var)
        else:
            ll_diff = torch.zeros_like(energy)
        ll_diffs_per_step.append([float(x) for x in ll_diff.tolist()])
        resample_weights = F.softmax((ll_diff + fk_lambda * log_G).reshape(S, K), dim=1)

        if step_idx < T - 1:
            g = torch.zeros_like(atom_coords_denoised)
            g[:, 0, :] = d; g[:, 1, :] = -d
            guidance_update = -guidance_weight * g
            atom_coords_denoised = atom_coords_denoised + guidance_update
            scaled_guidance_update = guidance_update * (-1.0) * step_scale * (sigma_t - t_hat) / t_hat

        ri = step_resample_draws[step_idx]
        ancestors_per_step.append([int(x) for x in ri.tolist()])
        atom_coords = atom_coords[ri]
        atom_coords_noisy = atom_coords_noisy[ri]
        atom_coords_denoised = atom_coords_denoised[ri]
        energy_traj = energy_traj[ri]
        scaled_guidance_update = scaled_guidance_update[ri]

        denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
        atom_coords = atom_coords_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma

    return {
        "final_coords": atom_coords,
        "ll_diffs_per_step": ll_diffs_per_step,
        "rotated_sgu_norms_per_step": rot_sgu_norms,
        "ancestors_per_step": ancestors_per_step,
        "final_energy_traj_shape": list(energy_traj.shape),
    }


def run_part_0b3_boltz_phys_fk_schema() -> Dict[str, Any]:
    # 1. SymmetricChainCOMPotential bug repro
    com_pot = boltz_pot.SymmetricChainCOMPotential()
    coords_com = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]], dtype=torch.float64)
    feats_com = {
        "atom_pad_mask": torch.ones((1, 4), dtype=torch.bool),
        "asym_id": torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        "entity_id": torch.tensor([[0, 0, 0, 0]], dtype=torch.long),
        "atom_to_token": torch.eye(4, dtype=torch.float32).unsqueeze(0),
        "symmetric_chain_index": torch.tensor([[[0], [1]]], dtype=torch.long),
    }
    params_com = {"buffer": 5.0}
    e_com = float(com_pot.compute(coords_com.float(), feats_com, params_com).item())
    reported_g0x = float(com_pot.compute_gradient(coords_com.float(), feats_com, params_com)[0, 0, 0].item())
    h_com = 2.0 ** -7
    cp = coords_com.float().clone(); cp[0, 0, 0] += h_com
    cm = coords_com.float().clone(); cm[0, 0, 0] -= h_com
    fd_g0x = float((com_pot.compute(cp, feats_com, params_com).item() - com_pot.compute(cm, feats_com, params_com).item()) / (2.0 * h_com))
    _require(abs(e_com - 3.0) < 1e-4 and abs(reported_g0x - 1.0) < 1e-4 and abs(fd_g0x - 1.0 / 3.0) < 1e-3, "COM bug repro fail")

    all_on_args = {
        "fk_steering": True, "physical_guidance_update": True, "contact_guidance_update": True,
        "num_particles": 2, "fk_lambda": 4.0, "fk_resampling_interval": 1, "num_gd_steps": 1,
    }
    fk_only_args = dict(all_on_args, physical_guidance_update=False, contact_guidance_update=False)
    all_pots = boltz_pot.get_potentials(all_on_args, boltz2=True)
    fk_only_pots = boltz_pot.get_potentials(fk_only_args, boltz2=True)
    pot_inventory = [
        {
            "class_name": p.__class__.__name__,
            "registered_when_fk_only": p.__class__.__name__ in {q.__class__.__name__ for q in fk_only_pots},
            "audit_status": (
                "EXPECTED_STOCK_BUG_REPRODUCED (scatter_reduce mean includes zero init)" if p.__class__.__name__ == "SymmetricChainCOMPotential"
                else ("EXPECTED_STOCK_BUG_REPRODUCED (potentials.py:165 sign bug)" if p.__class__.__name__ == "ContactPotentital"
                      else "REGISTERED_UNVERIFIED_ISOLATED_DO_NOT_SILENTLY_ACTIVATE")
            ),
        }
        for p in all_pots
    ]

    # 2. FK Audits: (a) stock IndexError, (b) empty-potential 3/6/3 chunking calls, (c) LIVE non-zero guidance+FK resampling branch!
    orig_get_potentials = boltz_diffv2.get_potentials
    orig_comp_aug = boltz_diffv2.compute_random_augmentation
    orig_multinomial = torch.multinomial
    orig_randn = torch.randn
    try:
        # (a) Stock FK nonzero-first-step IndexError
        boltz_diffv2.get_potentials = lambda steering_args, boltz2=True: []
        index_err_repro = {}
        for K_val in (1, 2):
            diff_bug, _ = _make_minimal_boltz_diffusion(3, 0.0, 1e9, 0.0)
            got_ie, ie_msg = False, ""
            try:
                torch.manual_seed(0)
                diff_bug.sample(
                    atom_mask=torch.ones((1, 4), dtype=torch.bool), num_sampling_steps=3, multiplicity=1, max_parallel_samples=4,
                    steering_args={"fk_steering": True, "num_particles": K_val, "fk_lambda": 4.0, "fk_resampling_interval": 1, "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 1},
                    feats={},
                )
            except IndexError as exc:
                got_ie, ie_msg = True, str(exc)
            _require(got_ie, f"Stock FK IndexError not reproduced K={K_val}")
            index_err_repro[f"K_{K_val}"] = {"index_error_reproduced": got_ie, "error_msg": ie_msg}

        # (b) Empty-potential valid chunking audit (S=2, K=2, T=3 -> 12 forwards, 2 outputs, 3/6/3 calls)
        chunk_audit = {}
        for mps in (4, 3, 2):
            diff_ok, clog = _make_minimal_boltz_diffusion(3, 0.8, 0.0, 1.0)
            torch.manual_seed(77)
            res_ok = diff_ok.sample(
                atom_mask=torch.ones((1, 4), dtype=torch.bool), num_sampling_steps=3, multiplicity=2, max_parallel_samples=mps,
                steering_args={"fk_steering": True, "num_particles": 2, "fk_lambda": 4.0, "fk_resampling_interval": 1, "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 1},
                feats={},
            )
            _require(list(res_ok["sample_atom_coords"].shape) == [2, 4, 3] and clog["particle_forwards"] == 12, "Chunking fail")
            chunk_audit[f"max_parallel_{mps}"] = {
                "workload_proxy_S_K_T": 12, "actual_particle_forwards": clog["particle_forwards"],
                "actual_denoiser_calls": clog["n_forward_calls"], "actual_chunk_sizes": clog["chunk_sizes"],
                "final_returned_samples": 2, "selection_opportunity_K": 2,
                "wallclock_equal_cost_claim": "UNKNOWN (chunk-level wallclock not asserted equal; see external timing ledger)",
            }
        _require(
            chunk_audit["max_parallel_4"]["actual_denoiser_calls"] == 3
            and chunk_audit["max_parallel_3"]["actual_denoiser_calls"] == 6
            and chunk_audit["max_parallel_2"]["actual_denoiser_calls"] == 3,
            "3/6/3 calls mismatch",
        )

        # (c) LIVE NON-ZERO FK GUIDANCE + RESAMPLING inside real AtomDiffusion.sample! (Codex #1 §166.3.4)
        # S=2 systems, K=3 particles per system (multiplicity=6), T=3 steps; contact_guidance_update=True + fk_steering=True!
        S_live, K_live, T_live = 2, 3, 3
        live_trace: Dict[str, Any] = {"energies": [], "grad_norms": [], "rots": [], "trs": [], "randns": [], "resample_indices": []}
        pot_live = _SyntheticPairQuadPotential(live_trace)
        boltz_diffv2.get_potentials = lambda steering_args, boltz2=True: [pot_live]

        def _traced_aug(mult_arg, device=None, dtype=torch.float32):
            R, tr = orig_comp_aug(mult_arg, device=device, dtype=dtype)
            live_trace["rots"].append(R.detach().clone())
            live_trace["trs"].append(tr.detach().clone())
            return R, tr

        def _traced_randn(*args, **kwargs):
            out = orig_randn(*args, **kwargs)
            live_trace["randns"].append(out.detach().clone())
            return out

        def _traced_multinomial(input_w, num_samples, replacement=False, **kwargs):
            idx = orig_multinomial(input_w, num_samples, replacement=replacement, **kwargs)
            full_idx = (idx + input_w.shape[1] * torch.arange(input_w.shape[0], device=input_w.device).unsqueeze(-1)).flatten()
            live_trace["resample_indices"].append(full_idx.detach().clone())
            return idx

        boltz_diffv2.compute_random_augmentation = _traced_aug
        torch.randn = _traced_randn
        torch.multinomial = _traced_multinomial

        diff_live, clog_live = _make_minimal_boltz_diffusion(T_live, 0.8, 0.0, 1.0)
        st_live = {
            "fk_steering": True, "num_particles": K_live, "fk_lambda": 0.002, "fk_resampling_interval": 1,
            "physical_guidance_update": False, "contact_guidance_update": True, "num_gd_steps": 1,
        }
        torch.manual_seed(2026)
        res_live = diff_live.sample(
            atom_mask=torch.ones((1, 4), dtype=torch.bool), num_sampling_steps=T_live,
            multiplicity=S_live, max_parallel_samples=6, steering_args=st_live, feats={},
        )
        live_out = res_live["sample_atom_coords"].detach().clone()

        # Restore before replay & second determinism check
        boltz_diffv2.compute_random_augmentation = orig_comp_aug
        torch.randn = orig_randn
        torch.multinomial = orig_multinomial

        # Re-run live with identical seed -> raw byte equality
        live_trace2: Dict[str, Any] = {"energies": [], "grad_norms": []}
        boltz_diffv2.get_potentials = lambda steering_args, boltz2=True: [_SyntheticPairQuadPotential(live_trace2)]
        diff_live2, _ = _make_minimal_boltz_diffusion(T_live, 0.8, 0.0, 1.0)
        torch.manual_seed(2026)
        res_live2 = diff_live2.sample(
            atom_mask=torch.ones((1, 4), dtype=torch.bool), num_sampling_steps=T_live,
            multiplicity=S_live, max_parallel_samples=6, steering_args=st_live, feats={},
        )
        live_det_eq = bool(live_out.contiguous().numpy().tobytes() == res_live2["sample_atom_coords"].contiguous().numpy().tobytes())
        _require(live_det_eq, "Live FK guidance+resampling determinism failed")

        # Independent reference replay using exact traced random draws & resample_indices
        sigmas_l = diff_live.sample_schedule(T_live)
        gammas_l = torch.where(sigmas_l > diff_live.gamma_min, diff_live.gamma_0, 0.0)
        # Note: randns[0] is init_noise; randns[1..3] are the 3 step eps draws (compute_random_augmentation uses scipy/torch.randn inside? Let's filter by shape [6,4,3]!)
        coord_randns = [r for r in live_trace["randns"] if tuple(r.shape) == (S_live * K_live, 4, 3)]
        _require(len(coord_randns) == 1 + T_live, f"Expected 4 coord randn draws, got {len(coord_randns)}")
        replay = _run_live_fk_reference_replay(
            sigmas_l, gammas_l, coord_randns[0], live_trace["rots"], live_trace["trs"], coord_randns[1:],
            live_trace["resample_indices"], S_live, K_live, diff_live.step_scale, diff_live.noise_scale, 0.002, 0.05,
        )
        live_vs_ref_err = float((live_out - replay["final_coords"]).abs().max().item())
        step1_ll_max = max(abs(x) for x in replay["ll_diffs_per_step"][1])
        step1_rot_sgu_norm = replay["rotated_sgu_norms_per_step"][1]
        step0_anc = replay["ancestors_per_step"][0]
        final_anc = replay["ancestors_per_step"][-1]
        _require(live_vs_ref_err <= 1e-4, f"Live FK vs reference replay err={live_vs_ref_err}")
        _require(step1_rot_sgu_norm > 1.0 and step1_ll_max > 1e-3, f"Live guidance shift / ll_diff did not fire: sgu={step1_rot_sgu_norm}, ll={step1_ll_max}")
        _require(len(set(step0_anc[:K_live])) >= 1 and len(final_anc) == S_live, "Live ancestor check fail")
        # Confirm non-trivial ancestor permutation happened (not identity [0,1,2,3,4,5] across both resampling steps)
        nontrivial_perm = any(anc != list(range(S_live * K_live)) for anc in replay["ancestors_per_step"][:-1])
        _require(nontrivial_perm, f"Expected non-trivial ancestor permutation, got {replay['ancestors_per_step']}")

        fk_audit = {
            "stock_fk_nonzero_first_step_index_error_expected_failure": index_err_repro,
            "valid_empty_potential_chunking_audit": chunk_audit,
            "live_nonzero_fk_guidance_and_resampling_audit": {
                "S": S_live, "K": K_live, "T": T_live,
                "actual_particle_forwards": clog_live["particle_forwards"],
                "final_returned_shape": list(live_out.shape),
                "fixed_rng_byte_identical": live_det_eq,
                "n_energy_evaluations": len(live_trace["energies"]),
                "n_gradient_evaluations": len(live_trace["grad_norms"]),
                "gradient_norms": live_trace["grad_norms"],
                "rotated_scaled_guidance_update_norms_per_step": replay["rotated_sgu_norms_per_step"],
                "ll_difference_per_step": replay["ll_diffs_per_step"],
                "step1_nonzero_ll_difference_fired": bool(step1_ll_max > 1e-3),
                "ancestors_per_step": replay["ancestors_per_step"],
                "nontrivial_ancestor_permutation_verified": nontrivial_perm,
                "final_top1_per_system_selected": final_anc,
                "live_vs_independent_reference_max_abs_err": live_vs_ref_err,
            },
            "caveat": "Synthetic quadratic potential FK audit verifies live control flow, shift rotation, transition correction, and ancestor permutation on this synthetic potential; it does NOT certify stock physical potentials.",
        }
    finally:
        boltz_diffv2.get_potentials = orig_get_potentials
        boltz_diffv2.compute_random_augmentation = orig_comp_aug
        torch.multinomial = orig_multinomial
        torch.randn = orig_randn

    # 3. Boltz-2 Schema, Constraints & MSA Audit (featurizerv2.py:433, distinct-from-query, truncation & subsampling!)
    p_tok = boltz_const.token_ids["ALA"]; g_tok = boltz_const.token_ids["GLY"]
    a_tok = boltz_const.token_ids["A"]; u_tok = boltz_const.token_ids["U"]; c_tok = boltz_const.token_ids["C"]; gn_tok = boltz_const.token_ids["G"]

    def _mk_token(tid, atom_idx, atom_num, res_idx, res_type, asym_id, entity_id, mol_type):
        t = np.zeros(1, dtype=Token)[0]
        t["token_idx"] = tid; t["atom_idx"] = atom_idx; t["atom_num"] = atom_num; t["res_idx"] = res_idx
        t["res_type"] = res_type; t["asym_id"] = asym_id; t["entity_id"] = entity_id; t["sym_id"] = 0
        t["mol_type"] = mol_type; t["center_idx"] = atom_idx; t["disto_idx"] = atom_idx
        t["resolved_mask"] = True; t["disto_mask"] = True
        return t

    tokens = np.array([
        _mk_token(0, 0, 3, 0, p_tok, 0, 0, boltz_const.chain_type_ids["PROTEIN"]),
        _mk_token(1, 3, 2, 1, g_tok, 0, 0, boltz_const.chain_type_ids["PROTEIN"]),
        _mk_token(2, 5, 4, 0, a_tok, 1, 1, boltz_const.chain_type_ids["RNA"]),
        _mk_token(3, 9, 3, 1, u_tok, 1, 1, boltz_const.chain_type_ids["RNA"]),
    ], dtype=Token)
    chains = np.zeros(2, dtype=Chain)
    chains[0]["name"] = "A"; chains[0]["mol_type"] = boltz_const.chain_type_ids["PROTEIN"]; chains[0]["entity_id"] = 0; chains[0]["asym_id"] = 0; chains[0]["atom_idx"] = 0; chains[0]["atom_num"] = 5; chains[0]["res_idx"] = 0; chains[0]["res_num"] = 2
    chains[1]["name"] = "B"; chains[1]["mol_type"] = boltz_const.chain_type_ids["RNA"]; chains[1]["entity_id"] = 1; chains[1]["asym_id"] = 1; chains[1]["atom_idx"] = 5; chains[1]["atom_num"] = 7; chains[1]["res_idx"] = 2; chains[1]["res_num"] = 2
    residues = np.zeros(4, dtype=Residue)
    for r_i, (rt, ridx) in enumerate([(p_tok, 0), (g_tok, 1), (a_tok, 0), (u_tok, 1)]):
        residues[r_i]["res_type"] = rt; residues[r_i]["res_idx"] = ridx; residues[r_i]["is_present"] = True

    class _DummyStruct:
        def __init__(self, ch, res): self.chains = ch; self.residues = res

    class _DummyTok:
        def __init__(self, toks, ch, res, msa_map=None):
            self.tokens = toks; self.structure = _DummyStruct(ch, res); self.msa = msa_map or {}

    dtok = _DummyTok(tokens, chains, residues)
    c_intra = process_contact_feature_constraints(dtok, [], [((1, 0), (1, 1), 12.0, True)])
    c_ff = process_contact_feature_constraints(dtok, [], [((1, 0), (1, 1), 12.0, False)])
    c_pok_con = process_contact_feature_constraints(dtok, [(1, [(0, 0)], 10.0, True)], [((0, 0), (1, 0), 8.0, True)])
    _require(tuple(c_intra["contact_pair_index"].shape) == (2, 12) and tuple(c_ff["contact_pair_index"].shape) == (2, 0) and tuple(c_pok_con["contact_pair_index"].shape) == (2, 33), "Contact constraint shape fail")

    def _mk_msa(seq_tok_ids: List[List[int]], dels: Optional[List[Tuple[int, Tuple[int, int]]]] = None) -> MSA:
        seqs, res, del_arr = [], [], []
        rc, dc = 0, 0
        for s_idx, row in enumerate(seq_tok_ids):
            rd = [d for d in (dels or []) if d[0] == s_idx]
            seqs.append((s_idx, -1, rc, rc + len(row), dc, dc + len(rd)))
            for tid in row: res.append((tid,))
            for _, p_c in rd: del_arr.append(p_c)
            rc += len(row); dc += len(rd)
        return MSA(
            sequences=np.array(seqs, dtype=MSASequence),
            deletions=np.array(del_arr, dtype=MSADeletion) if del_arr else np.zeros((0,), dtype=MSADeletion),
            residues=np.array(res, dtype=MSAResidue),
        )

    # Protein 3 rows (with row-1 deletion to prove bug affects BOTH protein & RNA!)
    msa_prot = _mk_msa([[p_tok, g_tok], [p_tok, p_tok], [g_tok, g_tok]], dels=[(1, (0, 3))])
    # RNA 3 rows (2 distinct non-query rows) and RNA 5 rows (row4 repeats query -> 4 non-row0 vs 3 distinct-from-query!)
    msa_rna_3 = _mk_msa([[a_tok, u_tok], [u_tok, a_tok], [a_tok, a_tok]], dels=[(1, (0, 2))])
    msa_rna_5_with_dup = _mk_msa([[a_tok, u_tok], [u_tok, a_tok], [a_tok, a_tok], [u_tok, u_tok], [a_tok, u_tok]], dels=[(1, (0, 2))])
    msa_rna_5_distinct = _mk_msa([[a_tok, u_tok], [u_tok, a_tok], [a_tok, a_tok], [c_tok, gn_tok], [gn_tok, c_tok]], dels=[(1, (0, 2))])

    f_off = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot}), np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)
    f_on3 = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot, 1: msa_rna_3}), np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)
    f_on5_dup = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot, 1: msa_rna_5_with_dup}), np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)
    f_on5_dist = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot, 1: msa_rna_5_distinct}), np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)
    # Truncation (max_seqs_batch=2) & Subsampling (msa_sampling=True, max_seqs_batch=3) controls!
    f_trunc2 = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot, 1: msa_rna_5_distinct}), np.random.default_rng(0), max_seqs_batch=2, max_seqs=2, msa_sampling=False)
    f_subsamp_a = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot, 1: msa_rna_5_distinct}), np.random.default_rng(42), max_seqs_batch=3, max_seqs=3, msa_sampling=True)
    f_subsamp_b = process_msa_features(_DummyTok(tokens, chains, residues, {0: msa_prot, 1: msa_rna_5_distinct}), np.random.default_rng(99), max_seqs_batch=3, max_seqs=3, msa_sampling=True)

    gap_id = int(boltz_const.token_ids["-"])
    q_rna = torch.tensor([a_tok, u_tok], dtype=torch.long)

    def _rna_row_stats(feat_d):
        rna_mat = feat_d["msa"][:, 2:4]
        non_row0_non_gap = int(((rna_mat[1:] != gap_id).any(dim=1)).sum().item())
        distinct_from_q = int((((rna_mat[1:] != gap_id).any(dim=1)) & ((rna_mat[1:] != q_rna).any(dim=1))).sum().item())
        non_row0_paired = int(feat_d["msa_paired"][1:].sum().item())
        row0_paired = int(feat_d["msa_paired"][0].sum().item())
        return {
            "msa_shape": list(feat_d["msa"].shape),
            "non_row0_non_gap_rna_rows": non_row0_non_gap,
            "distinct_from_query_rna_rows": distinct_from_q,
            "row0_paired_sum": row0_paired,
            "non_row0_paired_sum": non_row0_paired,
            "prot_has_deletion_max": float(feat_d["has_deletion"][:, 0:2].max().item()),
            "rna_has_deletion_max": float(feat_d["has_deletion"][:, 2:4].max().item()),
        }

    s_on3 = _rna_row_stats(f_on3)
    s_on5_dup = _rna_row_stats(f_on5_dup)
    s_on5_dist = _rna_row_stats(f_on5_dist)
    s_trunc2 = _rna_row_stats(f_trunc2)
    s_subsamp = _rna_row_stats(f_subsamp_a)
    s_subsamp["seed42_vs_seed99_differs"] = bool(
        f_subsamp_a["msa"].shape != f_subsamp_b["msa"].shape
        or not torch.equal(f_subsamp_a["msa"], f_subsamp_b["msa"])
    )
    s_subsamp["row0_query_preserved"] = bool(torch.equal(f_subsamp_a["msa"][0], f_on5_dist["msa"][0]))

    _require(s_on5_dup["non_row0_non_gap_rna_rows"] == 4 and s_on5_dup["distinct_from_query_rna_rows"] == 3, "ON5_dup distinct count mismatch")
    _require(s_on5_dist["non_row0_non_gap_rna_rows"] == 4 and s_on5_dist["distinct_from_query_rna_rows"] == 4, "ON5_dist distinct count mismatch")
    _require(s_on3["non_row0_paired_sum"] == 0 and s_on5_dup["non_row0_paired_sum"] == 0, "Expected non-row0 paired_sum == 0")
    _require(s_on3["prot_has_deletion_max"] == 0.0 and s_on3["rna_has_deletion_max"] == 0.0, "Expected featurizerv2.py:433 deletion clobber on both protein & RNA")
    _require(
        s_trunc2["msa_shape"][0] == 2 and s_trunc2["distinct_from_query_rna_rows"] == 1
        and 1 <= s_subsamp["msa_shape"][0] <= 3 and s_subsamp["row0_query_preserved"],
        f"Truncation/subsampling check fail: trunc={s_trunc2}, subsamp={s_subsamp}",
    )

    prot_prof_diff_3v3 = float((f_on3["profile"][0:2] - f_off["profile"][0:2]).abs().max().item())
    prot_prof_diff_5v3 = float((f_on5_dist["profile"][0:2] - f_off["profile"][0:2]).abs().max().item())
    _require(prot_prof_diff_3v3 == 0.0 and prot_prof_diff_5v3 > 0.05, "Profile dilution check fail")

    sch_src = Path(boltz_schema.__file__).read_text()
    fv2_lines = Path(inspect.getfile(Boltz2Featurizer)).read_text().splitlines()
    clobber_line_433 = fv2_lines[432].strip()
    _require("chain_deletions = chain_deletions[del_start:del_end]" in clobber_line_433, f"L433 mismatch: {clobber_line_433}")

    schema_audit = {
        "schema_regular_msa_protein_only_guard": {
            "execution_depth": "static_source_inspection_only (boltz/data/parse/schema.py not executed end-to-end)",
            "protein_only_branch_present": 'if entity_type == "protein":' in sch_src,
        },
        "featurizer_process_msa_features_synthetic_audit": {
            "execution_depth": "direct_function_call_synthetic_tokens_and_msas",
            "featurizerv2_L433_deletion_clobber_bug": {
                "line_number": 433,
                "loop_start_line": 434,
                "exact_source_line_433": clobber_line_433,
                "applies_to_both_protein_and_rna": True,
                "scope_note": "Confirmed strictly for deletion features (has_deletion/deletion_value/deletion_mean); does not claim residue token corruption.",
                "prot_has_deletion_max_despite_row1_del3": s_on3["prot_has_deletion_max"],
                "rna_has_deletion_max_despite_row1_del2": s_on3["rna_has_deletion_max"],
            },
            "on3_equal_depth_3v3": s_on3,
            "on5_deeper_rna_with_query_duplicate": s_on5_dup,
            "on5_deeper_rna_all_distinct": s_on5_dist,
            "truncation_control_max_seqs_2": s_trunc2,
            "subsampling_control_msa_sampling_true": s_subsamp,
            "prot_profile_max_abs_diff_3v3": prot_prof_diff_3v3,
            "prot_profile_max_abs_diff_5v3": prot_prof_diff_5v3,
        },
        "constraint_feature_shapes": {
            "execution_depth": "direct_function_call_process_contact_feature_constraints_only",
            "intra_rna_force_true_shape": list(c_intra["contact_pair_index"].shape),
            "force_false_shape": list(c_ff["contact_pair_index"].shape),
            "pocket_plus_overlapping_contact_force_true_shape": list(c_pok_con["contact_pair_index"].shape),
            "trunk_overwrite_note": "design_note_only (trunk featurization / forward pass NOT executed in 0B)",
        },
        "previous_report_only_18A_trunk_norms_sec126": {
            "source": "previous_report_only (Stage-0 §126; NOT computed in 0B)",
            "pocket_to_binder_18A": 42.67, "binder_to_pocket_18A": 46.28, "contact_18A": 44.15,
        },
    }

    return {
        "stock_symmetric_chain_com_bug_expected_failure": {
            "stock_energy": e_com, "stock_reported_grad_x0": reported_g0x, "central_fd_grad_x0": fd_g0x, "expected_stock_bug_reproduced": True,
        },
        "boltz2_physical_potential_inventory": pot_inventory,
        "boltz2_fk_control_flow_and_live_guidance_audit": fk_audit,
        "boltz2_schema_and_msa_audit": schema_audit,
        "part_0b3_pass": True,
    }


def main() -> None:
    _require(__debug__, "Running with python -O is forbidden")
    _block_network()
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Stage-0 Module 0B v2 Pure-Synthetic Audit (Zero-GPU, Offline, nobody)")
    ap.add_argument("--out_json", type=str, required=True, help="Output JSON path inside a nobody-writable directory")
    args = ap.parse_args()

    uid, gid = os.getuid(), os.getgid()
    _require(uid == 65534 and gid == 65534, f"Must run as UID/GID 65534 (nobody), got {uid}:{gid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CUDA_VISIBLE_DEVICES must be empty string ''")

    prelock_v1_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_v1.md")
    addendum_v11_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md")
    errata_v12_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_ERRATA_v1.2.md")
    _require(prelock_v1_sha == PRELOCK_V1_SHA, "Prelock v1 SHA mismatch")
    _require(addendum_v11_sha == ADDENDUM_V11_SHA, "Addendum v1.1 SHA mismatch")
    _require(errata_v12_sha == ERRATA_V12_SHA, "Errata v1.2 SHA mismatch")

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE0B_V2" in str(exc)
    _require(net_blocked, "Network block self-check failed")

    p1 = run_part_0b1_protenix_direct_x0()
    p2 = run_part_0b2_potentials_copy_outlier_geom()
    p3 = run_part_0b3_boltz_phys_fk_schema()

    report = {
        "schema": "phase5_card4_stage0b_potentials_synthetic_audit_v2",
        "evidentiary_upper_bound": (
            "Synthetic checks describe ONLY the listed constructed inputs, library versions, dtypes, and tolerances. "
            "Passing finite synthetic checks does NOT prove universal correctness, real-target gains, or cross-target robustness."
        ),
        "governing_prelocks": {
            "prelock_v1_sha256": prelock_v1_sha,
            "addendum_v1_1_sha256": addendum_v11_sha,
            "errata_v1_2_sha256": errata_v12_sha,
            "precedence": "errata_v1.2 supersedes addendum_v1.1 and prelock_v1 on any conflict",
        },
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": _sha256_file(Path(__file__)),
            "uid": uid,
            "gid": gid,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "network_hard_blocked": net_blocked,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "gpu_used": False,
            "real_weights_or_data_loaded": False,
            "external_wallclock_note": "External wallclock timings are recorded in stage0b_v2_external_timing.json outside this deterministic JSON to preserve exact cold-start byte-identity.",
        },
        "data_whitelist": [],
        "code_dependencies": _collect_all_code_dependencies(),
        "part_0b_1_protenix_rho0_direct_x0_and_rng": p1,
        "part_0b_2_scalar_potentials_copy_outlier_geom": p2,
        "part_0b_3_boltz_phys_fk_schema": p3,
        "STAGE0B_V2_PASS": True,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"STAGE0B_V2_PASS=TRUE uid={uid} n_deps={report['code_dependencies']['n_imported_local_modules']} out_sha={out_sha}")


if __name__ == "__main__":
    main()
