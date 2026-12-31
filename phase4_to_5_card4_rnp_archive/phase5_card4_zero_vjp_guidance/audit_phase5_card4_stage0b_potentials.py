#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-0 Module 0B:
Pure-Synthetic Numerical Audit of Zero-VJP Direct-x0 Guidance (Protenix-v2 Minimal B)
and Boltz-2 Potential / Copy-Semantics / Outlier / Physical-Stack / FK / Schema Semantics.

Governing Pre-Locks:
- PHASE5_CARD4_STAGE0_PRELOCK_v1.md (b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39)
- PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md (32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0)

Strict Boundaries:
- Runs ONLY as UID/GID 65534 (nobody), CUDA_VISIBLE_DEVICES='', network hard-blocked.
- ZERO real targets, ZERO real sequences, ZERO real weights, ZERO historical reports opened.
- ZERO modifications to installed Protenix or boltz 2.2.1 site-packages.
- Purely synthetic constructed inputs; finite checks prove ONLY listed inputs, versions, dtypes, and tolerances.
"""

from __future__ import annotations

import argparse
import dataclasses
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


ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C4_DIR = ROOT / "RFM_rnp_exec" / "phase5_card4_zero_vjp_guidance"
PROTENIX_ROOT = ROOT / "Protenix"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

import boltz
from boltz.data import const as boltz_const
from boltz.data.feature.featurizerv2 import Boltz2Featurizer, process_contact_feature_constraints
from boltz.data.parse import schema as boltz_schema
from boltz.data.types import (
    AtomV2,
    BondV2,
    Chain,
    Connection,
    Coords,
    Ensemble,
    Input,
    Interface,
    MSA,
    MSADeletion,
    MSAResidue,
    MSASequence,
    Record,
    Residue,
    StructureV2,
    Target,
    Token,
    TokenBondV2,
    Tokenized,
)
from boltz.model.modules import diffusionv2 as boltz_diffv2
from boltz.model.potentials import potentials as boltz_pot
from protenix.tfg import config as ptx_tfg_cfg
from protenix.tfg import engine as ptx_tfg_eng


PRELOCK_V1_SHA = "b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39"
ADDENDUM_V11_SHA = "32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0"


def _block_network() -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE0B")
    socket.socket = _deny  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"STAGE0B_ASSERTION_FAILED: {msg}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_code_dependencies() -> Dict[str, Dict[str, Any]]:
    mods = {
        "boltz_init": Path(boltz.__file__).resolve(),
        "boltz_potentials": Path(boltz_pot.__file__).resolve(),
        "boltz_diffusionv2": Path(boltz_diffv2.__file__).resolve(),
        "boltz_featurizerv2": Path(inspect.getfile(Boltz2Featurizer)).resolve(),
        "boltz_schema": Path(boltz_schema.__file__).resolve(),
        "protenix_tfg_config": Path(ptx_tfg_cfg.__file__).resolve(),
        "protenix_tfg_engine": Path(ptx_tfg_eng.__file__).resolve(),
        "protenix_generator": (PROTENIX_ROOT / "protenix" / "model" / "generator.py").resolve(),
    }
    return {
        k: {"path": str(p), "size_bytes": int(p.stat().st_size), "sha256": _sha256_file(p)}
        for k, p in mods.items()
    }


# =============================================================================
# Part 0B-1: Protenix rho=0 Direct-x0 & Step-Indexed RNG Isolation (Minimal B)
# =============================================================================

class _DummyScalarTerm:
    """Minimal compatible TFG term returning exact zero energy (for rho=mu=0 repro)."""
    name = "dummy_zero"

    def energy(self, x: torch.Tensor, input_feature_dict: Dict[str, Any], **kwargs: Any) -> torch.Tensor:
        return torch.zeros(x.shape[:-2], device=x.device, dtype=x.dtype)

    def __call__(self, x: torch.Tensor, input_feature_dict: Dict[str, Any], **kwargs: Any) -> torch.Tensor:
        return self.energy(x, input_feature_dict, **kwargs)


def _deterministic_step_generator(set_id: str, sample_idx: int, step_i: int, rng_item: str) -> torch.Generator:
    """Explicit key-derived CPU torch.Generator locking (set_id, sample_idx, step_i, rng_item)."""
    key = f"stage0b|{set_id}|s={sample_idx}|t={step_i}|{rng_item}".encode("utf-8")
    seed64 = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed64)
    return g


def step_indexed_direct_x0_rollout(
    denoise_net: Callable[..., torch.Tensor],
    noise_schedule: torch.Tensor,
    batch_shape: Tuple[int, ...],
    n_samples: int,
    n_atoms: int,
    set_id: str,
    step_scale_eta: float,
    gamma0: float,
    gamma_min: float,
    noise_scale_lambda: float,
    mu: float,
    inner_steps: int,
    grad_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    dtype: torch.dtype = torch.float64,
    sample_chunk_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Standalone step-indexed RNG-locked Zero-VJP direct-x0 rollout (no edit to Protenix/).
    - Locks initial noise and per-step churn by (set_id, sample_idx, step_i, rng_item) regardless of chunking.
    - Enforces torch.no_grad() on denoise_net (ZERO neural VJP).
    - Applies direct coordinate update x0_ref <- x0_ref + mu * grad_fn(x0_ref, step_i) ONLY when mu != 0 and inner_steps > 0.
    - Omits TFGEngine's discarded outer==outer_steps-1 extra randn_like so mu==0 is bit-identical to Base Euler.
    """
    n_steps = int(noise_schedule.shape[0] - 1)
    chunk_sz = n_samples if (sample_chunk_size is None or sample_chunk_size <= 0) else int(sample_chunk_size)

    def _draw_per_sample(step_i: int, rng_item: str, s_indices: Sequence[int]) -> torch.Tensor:
        pieces = []
        for s_idx in s_indices:
            g = _deterministic_step_generator(set_id, int(s_idx), step_i, rng_item)
            pieces.append(torch.randn((*batch_shape, 1, n_atoms, 3), generator=g, dtype=dtype))
        return torch.cat(pieces, dim=-3)

    final_chunks = []
    step_records: List[Dict[str, Any]] = []
    grad_enabled_in_denoiser_any = False

    for c_start in range(0, n_samples, chunk_sz):
        s_indices = list(range(c_start, min(n_samples, c_start + chunk_sz)))
        x_l = noise_schedule[0].to(dtype) * _draw_per_sample(-1, "init_noise", s_indices)
        chunk_steps = []
        for step_i in range(n_steps):
            c_tau_last = noise_schedule[step_i].to(dtype)
            c_tau = noise_schedule[step_i + 1].to(dtype)
            gamma = float(gamma0) if float(c_tau.item()) > float(gamma_min) else 0.0
            t_hat_scalar = c_tau_last * (gamma + 1.0)
            delta_noise_level = torch.sqrt(torch.clamp(t_hat_scalar ** 2 - c_tau_last ** 2, min=0.0))
            churn_eps = _draw_per_sample(step_i, "churn_noise", s_indices)
            x_noisy = x_l + float(noise_scale_lambda) * delta_noise_level * churn_eps

            t_hat = t_hat_scalar.reshape((1,) * (len(batch_shape) + 1)).expand(*batch_shape, len(s_indices)).to(dtype)

            with torch.no_grad():
                if torch.is_grad_enabled():
                    grad_enabled_in_denoiser_any = True
                x0 = denoise_net(x_noisy=x_noisy, t_hat_noise_level=t_hat)
            _require(not x0.requires_grad, "Denoiser output must not require grad")

            x0_ref = x0.detach().clone()
            delta_x0_total = torch.zeros_like(x0_ref)
            if mu != 0.0 and inner_steps > 0:
                _require(grad_fn is not None, "grad_fn required when mu != 0")
                for _ in range(inner_steps):
                    g_x0 = grad_fn(x0_ref, step_i)
                    _require(torch.isfinite(g_x0).all().item(), "Non-finite grad_x0")
                    step_delta = g_x0 * float(mu)
                    x0_ref = x0_ref + step_delta
                    delta_x0_total = delta_x0_total + step_delta

            direction = (x_noisy - x0_ref) / t_hat[..., None, None]
            dt = c_tau - t_hat
            x_next = x_noisy + float(step_scale_eta) * dt[..., None, None] * direction
            _require(torch.isfinite(x_next).all().item(), "Non-finite x_next")

            chunk_steps.append({
                "step_i": step_i,
                "c_tau": float(c_tau.item()),
                "t_hat": float(t_hat_scalar.item()),
                "x_next": x_next.contiguous(),
                "churn_eps": churn_eps.contiguous(),
                "delta_x0_total": delta_x0_total.contiguous(),
            })
            x_l = x_next
        final_chunks.append(x_l)
        if c_start == 0:
            step_records = chunk_steps
        else:
            for idx_s, rec in enumerate(chunk_steps):
                step_records[idx_s]["x_next"] = torch.cat([step_records[idx_s]["x_next"], rec["x_next"]], dim=-3).contiguous()
                step_records[idx_s]["churn_eps"] = torch.cat([step_records[idx_s]["churn_eps"], rec["churn_eps"]], dim=-3).contiguous()
                step_records[idx_s]["delta_x0_total"] = torch.cat([step_records[idx_s]["delta_x0_total"], rec["delta_x0_total"]], dim=-3).contiguous()

    return {
        "x_final": torch.cat(final_chunks, dim=-3).contiguous(),
        "step_records": step_records,
        "grad_enabled_in_denoiser_any": grad_enabled_in_denoiser_any,
    }


def run_part_0b1_protenix_direct_x0() -> Dict[str, Any]:
    # 1. Reproduce Codex #1 §162.1 exact TFGEngine.step extra-randn_like bug
    # Pinned to CPU FP32, seed=162, shape=(1,4,3), real TFGConfig field names
    cfg_dict = {
        "enable": True,
        "rho": 0.0,
        "mu": 0.0,
        "mc": {"std": 0.0, "batch": 1},
        "steps": {"tfg_outer": 1, "tfg_inner": 0, "projection_outer": 0, "projection_inner": 0},
        "terms": {"PairwiseDistancePotential": {"weight": 0.0}},
    }
    parsed_cfg = ptx_tfg_cfg.parse_tfg_config(cfg_dict)
    _require(parsed_cfg.rho == 0.0 and parsed_cfg.mu == 0.0 and parsed_cfg.eps_std == 0.0, "TFGConfig parse mismatch")
    _require(parsed_cfg.outer_steps == 1 and parsed_cfg.inner_steps == 0 and parsed_cfg.projection_outer_steps == 0 and parsed_cfg.projection_inner_steps == 0, "TFGConfig steps mismatch")

    def _dummy_denoise(x_noisy, t_hat_noise_level, **kwargs):
        return 0.5 * x_noisy

    # Base Euler path
    torch.manual_seed(162)
    x_in_base = torch.randn((1, 4, 3), dtype=torch.float32)
    t_hat = torch.tensor([2.0], dtype=torch.float32)
    c_tau = torch.tensor(1.0, dtype=torch.float32)
    eta = 1.5
    x0_b = _dummy_denoise(x_in_base, t_hat)
    x_next_base = x_in_base + eta * (c_tau - t_hat)[..., None, None] * ((x_in_base - x0_b) / t_hat[..., None, None])
    rng_after_base = torch.get_rng_state().clone()
    next_noise_base = torch.randn((1, 4, 3), dtype=torch.float32)

    # Stock TFGEngine.step path with same seed=162
    torch.manual_seed(162)
    x_in_tfg = torch.randn((1, 4, 3), dtype=torch.float32)
    _require(x_in_tfg.contiguous().numpy().tobytes() == x_in_base.contiguous().numpy().tobytes(), "Init mismatch")
    tfg_eng = ptx_tfg_eng.TFGEngine(parsed_cfg, device=torch.device("cpu"), dtype=torch.float32)
    dummy_tfg_feats = {
        "ref_element": torch.zeros((4, 128), dtype=torch.float32),
        "pairwise_distance_index": torch.zeros((2, 0), dtype=torch.long),
        "pairwise_distance_is_bond": torch.zeros((0,), dtype=torch.bool),
        "pairwise_distance_is_angle": torch.zeros((0,), dtype=torch.bool),
        "pairwise_distance_upper_bound": torch.zeros((0,), dtype=torch.float32),
        "pairwise_distance_lower_bound": torch.zeros((0,), dtype=torch.float32),
    }
    x_next_tfg = tfg_eng.step(
        _dummy_denoise,
        x=x_in_tfg,
        t_hat=t_hat,
        input_feature_dict=dummy_tfg_feats,
        s_inputs=None, s_trunk=None, z_trunk=None, pair_z=None, p_lm=None, c_l=None,
        chunk_size=None, inplace_safe=False, enable_efficient_fusion=False,
        c_tau=c_tau, step_i=0, num_diffusion_steps=5, step_scale_eta=eta,
    )
    rng_after_tfg = torch.get_rng_state().clone()
    next_noise_tfg = torch.randn((1, 4, 3), dtype=torch.float32)

    single_step_diff = float((x_next_tfg - x_next_base).abs().max().item())
    rng_state_changed = bool(rng_after_tfg.numpy().tobytes() != rng_after_base.numpy().tobytes())
    next_noise_max_diff = float((next_noise_tfg - next_noise_base).abs().max().item())
    _require(single_step_diff == 0.0, f"Expected single_step_diff==0.0, got {single_step_diff}")
    _require(rng_state_changed and next_noise_max_diff > 1.0, "Failed to reproduce TFGEngine extra randn_like RNG drift")

    # 2. Step-indexed RNG-locked wrapper: mu=0 vs Base Euler bit-identical (shape, dtype, finiteness, raw tobytes)
    # Non-square batch (2,) x n_samples=3 x n_atoms=5 x 3, 4 steps ending at c_tau=0.0
    schedule = torch.tensor([10.0, 4.0, 1.5, 0.4, 0.0], dtype=torch.float64)

    def _base_denoise(x_noisy, t_hat_noise_level):
        # Deterministic smooth affine denoiser depending on x_noisy and t_hat
        return 0.7 * x_noisy + 0.1 * t_hat_noise_level[..., None, None]

    # Chunking invariance + zero-arm exact parity (chunk=3 vs chunk=2)
    base_full = step_indexed_direct_x0_rollout(
        _base_denoise, schedule, batch_shape=(2,), n_samples=3, n_atoms=5,
        set_id="u", step_scale_eta=1.5, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
        mu=0.0, inner_steps=0, grad_fn=None, dtype=torch.float64, sample_chunk_size=3,
    )
    zero_wrap_chunk2 = step_indexed_direct_x0_rollout(
        _base_denoise, schedule, batch_shape=(2,), n_samples=3, n_atoms=5,
        set_id="u", step_scale_eta=1.5, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
        mu=0.0, inner_steps=5, grad_fn=lambda x, s: torch.ones_like(x), dtype=torch.float64, sample_chunk_size=2,
    )
    per_step_byte_parity = []
    for sb, sz in zip(base_full["step_records"], zero_wrap_chunk2["step_records"]):
        coords_eq = (
            sb["x_next"].shape == sz["x_next"].shape
            and sb["x_next"].dtype == sz["x_next"].dtype
            and bool(torch.isfinite(sz["x_next"]).all().item())
            and sb["x_next"].numpy().tobytes() == sz["x_next"].numpy().tobytes()
        )
        noise_eq = (
            sb["churn_eps"].shape == sz["churn_eps"].shape
            and sb["churn_eps"].dtype == sz["churn_eps"].dtype
            and sb["churn_eps"].numpy().tobytes() == sz["churn_eps"].numpy().tobytes()
        )
        _require(coords_eq and noise_eq, f"Zero-arm byte parity failed at step {sb['step_i']}")
        per_step_byte_parity.append({
            "step_i": sb["step_i"],
            "shape": list(sz["x_next"].shape),
            "dtype": str(sz["x_next"].dtype),
            "finite": True,
            "coords_raw_bytes_identical": coords_eq,
            "churn_noise_raw_bytes_identical": noise_eq,
            "max_abs_diff": float((sb["x_next"] - sz["x_next"]).abs().max().item()),
        })

    # 3. Active non-zero mu > 0 propagation identity check (preventing silent no-op pass!)
    # Single-step isolated response at EACH step (including final step c_tau=0) using constant analytic grad_fn
    const_g = torch.arange(2 * 3 * 5 * 3, dtype=torch.float64).reshape(2, 3, 5, 3) * 0.01 - 0.3
    mu_val = 0.25
    inner_k = 3
    eta_val = 1.5
    prop_checks_fp64 = []
    for step_idx in range(len(schedule) - 1):
        sub_sched = schedule[step_idx : step_idx + 2]
        r0 = step_indexed_direct_x0_rollout(
            _base_denoise, sub_sched, batch_shape=(2,), n_samples=3, n_atoms=5,
            set_id=f"prop_{step_idx}", step_scale_eta=eta_val, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
            mu=0.0, inner_steps=0, grad_fn=None, dtype=torch.float64,
        )
        r1 = step_indexed_direct_x0_rollout(
            _base_denoise, sub_sched, batch_shape=(2,), n_samples=3, n_atoms=5,
            set_id=f"prop_{step_idx}", step_scale_eta=eta_val, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
            mu=mu_val, inner_steps=inner_k, grad_fn=lambda x, s: const_g, dtype=torch.float64,
        )
        rec1 = r1["step_records"][0]
        c_tau_v = rec1["c_tau"]
        t_hat_v = rec1["t_hat"]
        delta_x0 = mu_val * inner_k * const_g
        expected_dx_next = eta_val * (1.0 - c_tau_v / t_hat_v) * delta_x0
        actual_dx_next = r1["x_final"] - r0["x_final"]
        max_err = float((actual_dx_next - expected_dx_next).abs().max().item())
        actual_norm = float(actual_dx_next.norm().item())
        _require(actual_norm > 0.1 and max_err <= 1e-12, f"Propagation check failed at step {step_idx}: err={max_err}")
        prop_checks_fp64.append({
            "step_i": step_idx,
            "c_tau": c_tau_v,
            "t_hat": t_hat_v,
            "is_last_step_ctau_zero": bool(c_tau_v == 0.0),
            "expected_coeff_eta_1_minus_ctau_over_that": float(eta_val * (1.0 - c_tau_v / t_hat_v)),
            "actual_dx_next_l2_norm": actual_norm,
            "max_abs_err_vs_analytic_formula": max_err,
            "grad_enabled_in_denoiser": r1["grad_enabled_in_denoiser_any"],
        })

    # Separate FP32 check
    r0_32 = step_indexed_direct_x0_rollout(
        _base_denoise, schedule[-2:].float(), batch_shape=(2,), n_samples=3, n_atoms=5,
        set_id="prop_fp32_last", step_scale_eta=eta_val, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
        mu=0.0, inner_steps=0, grad_fn=None, dtype=torch.float32,
    )
    r1_32 = step_indexed_direct_x0_rollout(
        _base_denoise, schedule[-2:].float(), batch_shape=(2,), n_samples=3, n_atoms=5,
        set_id="prop_fp32_last", step_scale_eta=eta_val, gamma0=0.4, gamma_min=0.2, noise_scale_lambda=1.003,
        mu=mu_val, inner_steps=inner_k, grad_fn=lambda x, s: const_g.float(), dtype=torch.float32,
    )
    fp32_last_err = float(((r1_32["x_final"] - r0_32["x_final"]) - (eta_val * mu_val * inner_k * const_g.float())).abs().max().item())
    _require(fp32_last_err <= 1e-5, f"FP32 last step err={fp32_last_err}")

    return {
        "upstream_tfg_extra_randn_like_repro": {
            "pinned_context": "CPU FP32, seed=162, shape=(1,4,3), mc.std=0, steps.projection_outer=0, steps.projection_inner=0, steps.tfg_outer=1, rho=0, mu=0",
            "single_step_output_max_abs_diff_vs_euler": single_step_diff,
            "global_rng_state_mutated_by_discarded_randn_like": rng_state_changed,
            "next_noise_max_abs_diff_vs_euler": next_noise_max_diff,
            "expected_stock_rng_bug_reproduced": True,
        },
        "step_indexed_wrapper_zero_arm_vs_base_chunk_invariance": {
            "batch_shape": [2],
            "n_samples": 3,
            "n_atoms": 5,
            "compared_chunk_sizes": [3, 2],
            "per_step_byte_parity": per_step_byte_parity,
            "all_steps_raw_bytes_identical": True,
        },
        "active_nonzero_mu_propagation_identity_fp64": prop_checks_fp64,
        "active_nonzero_mu_last_step_fp32_max_abs_err": fp32_last_err,
        "mc_vs_fk_dimension_note": "Protenix TFG mc.batch averages local Gaussian perturbations around x0 within a single trajectory; it is strictly distinct from Boltz FK multi-particle trajectory resampling.",
        "part_0b1_pass": True,
    }


# =============================================================================
# Part 0B-2: Scalar Potentials (Stock Bug, True Boltz, LSE, Outlier Matrix),
#            Copy-Assignment Semantics, and Atom-Level Geometry Fixtures
# =============================================================================

def _pair_excess_and_deriv(
    dists: torch.Tensor,
    upper: torch.Tensor,
    variant: str,
    k: float,
    delta: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-pair energy e(r) and de/dr for r = max(0, d - upper)."""
    r = torch.clamp(dists - upper, min=0.0)
    active = dists > upper
    if variant == "linear":
        e = k * r
        de_dr = torch.where(active, torch.full_like(r, float(k)), torch.zeros_like(r))
    elif variant == "huber":
        # Smooth quadratic for 0 < r <= delta, linear with slope k for r > delta
        quad = active & (r <= delta)
        lin = active & (r > delta)
        e = torch.where(quad, 0.5 * (k / delta) * (r ** 2), torch.where(lin, k * (r - 0.5 * delta), torch.zeros_like(r)))
        de_dr = torch.where(quad, (k / delta) * r, torch.where(lin, torch.full_like(r, float(k)), torch.zeros_like(r)))
    elif variant == "cauchy":
        # phi(r) = (k * delta / 2) * log(1 + (r/delta)^2); dphi/dr = k * (r/delta) / (1 + (r/delta)^2), peaks at k/2 at r=delta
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
    require_nonempty: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """LogSumExp smooth-min contact potential:
      E_g = -(1/lam) * log( (1/|g|) * sum_{i in g} exp(-lam * e_i) )   for lam > 0
      E_g = (1/|g|) * sum_{i in g} e_i                                 for lam == 0
      dE_g / de_i = softmax(-lam * e)_i >= 0  (exact, monotone, zero artificial repulsion!)
    Handles stabilization via m_g = min_{i in g} e_i so large energies like (60, 61) at lam=8 never underflow.
    Rejects non-finite coords/bounds and explicit empty required groups; excludes all-padding groups via active_mask.
    """
    if not torch.isfinite(coords).all().item():
        raise ValueError("Non-finite coordinates rejected")
    if not torch.isfinite(upper_bounds).all().item():
        raise ValueError("Non-finite upper_bounds rejected")
    if union_lambda < 0.0 or not math.isfinite(union_lambda):
        raise ValueError(f"Invalid union_lambda={union_lambda}")

    if pair_index.shape[1] == 0:
        if require_nonempty:
            raise ValueError("Explicit empty required restraint group rejected")
        return torch.zeros((), dtype=coords.dtype, device=coords.device), torch.zeros_like(coords), {"n_active_groups": 0}

    if active_mask is not None:
        m = active_mask.bool()
        if not m.any().item():
            # All-padding inactive group cleanly excluded via mask
            return torch.zeros((), dtype=coords.dtype, device=coords.device), torch.zeros_like(coords), {"n_active_groups": 0, "all_padding_excluded": True}
        pair_index = pair_index[:, m]
        union_index = union_index[m]
        upper_bounds = upper_bounds[m]

    i_idx, j_idx = pair_index[0], pair_index[1]
    diff = coords[i_idx] - coords[j_idx]  # [M, 3]
    dist_sq = (diff ** 2).sum(dim=-1)
    dists = torch.sqrt(dist_sq)
    # Safe unit direction when d == 0
    safe_dists = torch.where(dists > 0.0, dists, torch.ones_like(dists))
    unit_vec = torch.where((dists > 0.0).unsqueeze(-1), diff / safe_dists.unsqueeze(-1), torch.zeros_like(diff))

    e, de_dr = _pair_excess_and_deriv(dists, upper_bounds, variant=variant, k=k, delta=delta)
    # When dist == 0, upper_bounds > 0 -> active is False -> de_dr == 0; if upper == 0 & dist == 0 -> safe 0 grad

    uniq_groups = torch.unique(union_index, sorted=True)
    total_energy = torch.zeros((), dtype=coords.dtype, device=coords.device)
    weights = torch.zeros_like(e)
    per_group_energies: Dict[int, float] = {}

    for g_val in uniq_groups.tolist():
        g_mask = union_index == g_val
        eg = e[g_mask]
        ng = int(eg.numel())
        if union_lambda == 0.0:
            Eg = eg.mean()
            wg = torch.full_like(eg, 1.0 / ng)
        else:
            lam = float(union_lambda)
            m_min = eg.min()
            shifted = -lam * (eg - m_min)  # <= 0, at least one entry is exact 0 -> expm1 mean in [-(ng-1)/ng, 0]
            # Cancellation-free & underflow-free exact LogSumExp mean across ALL lam in (0, inf)!
            lse_mean = torch.log1p(torch.expm1(shifted).mean())
            Eg = m_min - lse_mean / lam
            wg = torch.softmax(shifted, dim=0)
        total_energy = total_energy + Eg
        weights[g_mask] = wg
        per_group_energies[int(g_val)] = float(Eg.item())

    # dE/d(coord_i) = (w * de_dr) * unit_vec ; dE/d(coord_j) = -(w * de_dr) * unit_vec
    coeff = (weights * de_dr).unsqueeze(-1) * unit_vec  # [M, 3]
    grad = torch.zeros_like(coords)
    grad.index_add_(0, i_idx, coeff)
    grad.index_add_(0, j_idx, -coeff)

    return total_energy, grad, {
        "n_active_groups": int(uniq_groups.numel()),
        "per_group_energies": per_group_energies,
        "weights": [float(x) for x in weights.tolist()],
        "min_weight": float(weights.min().item()),
        "max_weight": float(weights.max().item()),
    }


def _boltzmann_softmin_energy_and_grad(
    coords: torch.Tensor,
    pair_index: torch.Tensor,
    union_index: torch.Tensor,
    upper_bounds: torch.Tensor,
    union_lambda: float,
    sign_bug: bool,
) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    """Boltzmann soft-min E = sum(e * softmax(-lam*e)) with either stock sign_bug (+lam) or true (-lam)."""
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
            cp = coords.clone()
            cm = coords.clone()
            cp[i, j] += h
            cm[i, j] -= h
            g[i, j] = (energy_fn(cp) - energy_fn(cm)) / (2.0 * h)
    return g


def run_part_0b2_potentials_copy_outlier_geom() -> Dict[str, Any]:
    # 1. Stock boltz 2.2.1 ContactPotentital bug repro & True Boltzmann negative-weight repro
    lam_ref = 2.151531370959961
    c_two_f64 = torch.tensor([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [-21.0, 0.0, 0.0]], dtype=torch.float64)
    p_two = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    u_two = torch.tensor([0, 0], dtype=torch.long)
    ub_two = torch.tensor([18.0, 18.0], dtype=torch.float64)

    # Actual upstream boltz 2.2.1 ContactPotentital in FP32
    cp_stock = boltz_pot.ContactPotentital()
    feats_two_f32 = {
        "contact_pair_index": p_two.unsqueeze(0),
        "contact_union_index": u_two.unsqueeze(0),
        "contact_negation_mask": torch.ones((1, 2), dtype=torch.bool),
        "contact_thresholds": ub_two.float().unsqueeze(0),
    }
    params_stock = {"union_lambda": lam_ref}
    g_stock_f32 = cp_stock.compute_gradient(c_two_f64.float().unsqueeze(0), feats_two_f32, params_stock)[0]
    e_true_b, g_true_b_f64, w_true_b = _boltzmann_softmin_energy_and_grad(c_two_f64, p_two, u_two, ub_two, lam_ref, sign_bug=False)
    _, g_bug_f64, w_bug = _boltzmann_softmin_energy_and_grad(c_two_f64, p_two, u_two, ub_two, lam_ref, sign_bug=True)
    fd_true_b = _central_fd_grad(lambda c: _boltzmann_softmin_energy_and_grad(c, p_two, u_two, ub_two, lam_ref, False)[0], c_two_f64, h=1e-6)
    stock_vs_fd_err = float((g_stock_f32.double() - fd_true_b).abs().max().item())
    true_b_vs_fd_err = float((g_true_b_f64 - fd_true_b).abs().max().item())
    _require(abs(stock_vs_fd_err - 0.80323559) < 1e-4, f"Expected ~0.80323559 stock err, got {stock_vs_fd_err}")
    _require(abs(w_bug[1] - 0.304997) < 1e-4 and abs(w_true_b[1] - (-0.096621)) < 1e-4, f"Weights mismatch: bug={w_bug}, true={w_true_b}")
    _require(true_b_vs_fd_err <= 1e-6, f"True Boltzmann FD err={true_b_vs_fd_err}")

    # 2. LogSumExpContactPotential comprehensive FP64 FD, directional, net force/torque, SE(3), permutation, edge cases
    rng = np.random.default_rng(404)
    c_gen = torch.tensor(rng.normal(scale=12.0, size=(8, 3)), dtype=torch.float64)
    # Construct 2 groups with overlapping endpoints (shared atom 0) and guaranteed > upper
    p_gen = torch.tensor([[0, 0, 1, 2, 0], [3, 4, 5, 6, 7]], dtype=torch.long)
    u_gen = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    ub_gen = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0], dtype=torch.float64)
    # Ensure all distances strictly > 2.5 (smooth interior)
    for k_idx in range(p_gen.shape[1]):
        d_val = float((c_gen[p_gen[0, k_idx]] - c_gen[p_gen[1, k_idx]]).norm().item())
        if d_val <= 3.0:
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
        # Directional derivative
        v_dir = torch.tensor(rng.normal(size=c_gen.shape), dtype=torch.float64)
        v_dir = v_dir / v_dir.norm()
        h_d = 1e-6
        d_num = float((lse_contact_energy_and_grad(c_gen + h_d * v_dir, p_gen, u_gen, ub_gen, lam_v)[0]
                       - lse_contact_energy_and_grad(c_gen - h_d * v_dir, p_gen, u_gen, ub_gen, lam_v)[0]).item() / (2.0 * h_d))
        d_ana = float((G_lse * v_dir).sum().item())
        dir_err = abs(d_num - d_ana)
        _require(dir_err <= 1e-7, f"Directional deriv err={dir_err}")
        # Total net force & total-system net torque around origin and arbitrary pivot
        net_force = float(G_lse.sum(dim=0).norm().item())
        pivot = torch.tensor([3.1, -2.4, 5.7], dtype=torch.float64)
        net_torque_origin = float(torch.linalg.cross(c_gen, G_lse, dim=-1).sum(dim=0).norm().item())
        net_torque_pivot = float(torch.linalg.cross(c_gen - pivot, G_lse, dim=-1).sum(dim=0).norm().item())
        _require(net_force <= 1e-12 and net_torque_origin <= 1e-12 and net_torque_pivot <= 1e-12, "Conservation fail")
        # Group-0 local torque about pivot (atoms 0,3,4 only vs total)
        _, G_g0, _ = lse_contact_energy_and_grad(c_gen, p_gen[:, :2], u_gen[:2], ub_gen[:2], lam_v)
        g0_atom0_torque = float(torch.linalg.cross(c_gen[0] - pivot, G_g0[0], dim=-1).norm().item())
        _require(meta_lse["min_weight"] >= 0.0, "Negative weight in LSE!")
        lse_fd_by_lam[f"lam_{lam_v}"] = {
            "energy": float(E_lse.item()),
            "fd_max_abs_err": fd_errs,
            "directional_deriv_abs_err": dir_err,
            "net_force_norm": net_force,
            "total_system_net_torque_origin": net_torque_origin,
            "total_system_net_torque_pivot": net_torque_pivot,
            "local_group0_atom0_torque_about_pivot": g0_atom0_torque,
            "min_weight_nonneg": meta_lse["min_weight"],
        }

    # SE(3) translation/rotation & pair permutation equivariance for LSE
    t_shift = torch.tensor([11.0, -7.0, 4.5], dtype=torch.float64)
    ang = 0.63
    R_rot = torch.tensor([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    E0, G0, _ = lse_contact_energy_and_grad(c_gen, p_gen, u_gen, ub_gen, 2.0)
    E_se3, G_se3, _ = lse_contact_energy_and_grad((c_gen @ R_rot.T) + t_shift, p_gen, u_gen, ub_gen, 2.0)
    se3_e_err = abs(float(E_se3.item()) - float(E0.item()))
    se3_g_err = float((G_se3 - (G0 @ R_rot.T)).abs().max().item())
    perm = torch.tensor([4, 2, 0, 3, 1], dtype=torch.long)
    E_perm, G_perm, _ = lse_contact_energy_and_grad(c_gen, p_gen[:, perm], u_gen[perm], ub_gen[perm], 2.0)
    perm_e_err = abs(float(E_perm.item()) - float(E0.item()))
    perm_g_err = float((G_perm - G0).abs().max().item())
    _require(se3_e_err <= 1e-12 and se3_g_err <= 1e-12 and perm_e_err <= 1e-12 and perm_g_err <= 1e-12, "Equivariance fail")

    # Separate FP32 LSE check
    E_f32, G_f32, _ = lse_contact_energy_and_grad(c_gen.float(), p_gen, u_gen, ub_gen.float(), 2.0)
    f32_grad_err = float((G_f32.double() - G0).abs().max().item())
    _require(f32_grad_err <= 1e-5, f"FP32 LSE err={f32_grad_err}")

    # Exact finite-lambda formula on e=(0, 10) (Addendum v1.1 §2.4): [ln(2) - log1p(exp(-10*lam))]/lam
    c_0_10 = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [28.0, 0.0, 0.0]], dtype=torch.float64)  # d=10 (e=0), d=28 (e=10) with upper=18
    p_0_10 = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    u_0_10 = torch.tensor([0, 0], dtype=torch.long)
    ub_0_10 = torch.tensor([18.0, 18.0], dtype=torch.float64)
    finite_lam_e010 = {}
    for lv in (0.0, 1e-8, 1e-4, 0.1, 2.0):
        ev, gv, mv = lse_contact_energy_and_grad(c_0_10, p_0_10, u_0_10, ub_0_10, lv)
        exact_v = 5.0 if lv == 0.0 else (math.log(2.0) - math.log1p(math.exp(-10.0 * lv))) / lv
        asymp_v = None if lv == 0.0 else math.log(2.0) / lv
        err_v = abs(float(ev.item()) - exact_v)
        _require(err_v <= 1e-7 if lv > 0 and lv < 1e-6 else err_v <= 1e-12, f"e=(0,10) lam={lv} err={err_v}")
        finite_lam_e010[f"lam_{lv}"] = {
            "computed_E": float(ev.item()),
            "exact_formula_E": exact_v,
            "large_lam_asymptote_ln2_over_lam": asymp_v,
            "abs_err": err_v,
            "unsatisfied_pair_weight_s2": mv["weights"][1],
            "unsatisfied_atom_grad_norm": float(gv[2].norm().item()),
        }

    # Edge cases: (60,61) at lam=8 underflow, |g|=1, all-equal, empty required rejected, all-padding excluded, non-finite rejected, d=0, threshold one-sided
    c_uf = torch.tensor([[0.0, 0.0, 0.0], [78.0, 0.0, 0.0], [79.0, 0.0, 0.0]], dtype=torch.float64)  # e=(60, 61)
    e_uf, g_uf, m_uf = lse_contact_energy_and_grad(c_uf, p_0_10, u_0_10, ub_0_10, 8.0)
    _require(torch.isfinite(e_uf).item() and torch.isfinite(g_uf).all().item() and abs(float(e_uf.item()) - (60.0 + (math.log(2.0) - math.log1p(math.exp(-8.0))) / 8.0)) <= 1e-12, "Underflow fail")

    # |g|=1 and all-equal
    e_s1, g_s1, _ = lse_contact_energy_and_grad(c_0_10[:2], torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([5.0], dtype=torch.float64), 2.0)
    _require(abs(float(e_s1.item()) - 5.0) <= 1e-12, "Single item fail")
    c_eq = torch.tensor([[0.0, 0.0, 0.0], [22.0, 0.0, 0.0], [-22.0, 0.0, 0.0]], dtype=torch.float64)
    e_eq, g_eq, m_eq = lse_contact_energy_and_grad(c_eq, p_0_10, u_0_10, ub_0_10, 2.0)
    _require(abs(float(e_eq.item()) - 4.0) <= 1e-12 and abs(m_eq["weights"][0] - 0.5) <= 1e-12, "All-equal fail")

    # Explicit empty required group -> ValueError; all-padding inactive group via mask -> 0.0
    empty_rejected = False
    try:
        lse_contact_energy_and_grad(c_0_10, torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.long), torch.empty((0,), dtype=torch.float64), 2.0, require_nonempty=True)
    except ValueError:
        empty_rejected = True
    _require(empty_rejected, "Empty group was not rejected")
    e_pad, g_pad, m_pad = lse_contact_energy_and_grad(c_0_10, p_0_10, u_0_10, ub_0_10, 2.0, active_mask=torch.tensor([False, False]))
    _require(float(e_pad.item()) == 0.0 and float(g_pad.abs().max().item()) == 0.0 and m_pad.get("all_padding_excluded"), "Padding exclusion fail")

    # Non-finite rejection
    nonfinite_rejected = False
    c_nan = c_0_10.clone()
    c_nan[0, 0] = float("nan")
    try:
        lse_contact_energy_and_grad(c_nan, p_0_10, u_0_10, ub_0_10, 2.0)
    except ValueError:
        nonfinite_rejected = True
    _require(nonfinite_rejected, "Non-finite coords not rejected")

    # d=0 safe guard and threshold d=upper one-sided derivatives
    c_d0 = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    e_d0, g_d0, _ = lse_contact_energy_and_grad(c_d0, torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([18.0], dtype=torch.float64), 2.0)
    _require(torch.isfinite(e_d0).item() and torch.isfinite(g_d0).all().item() and float(e_d0.item()) == 0.0 and float(g_d0.abs().max().item()) == 0.0, "d=0 fail")
    c_th = torch.tensor([[0.0, 0.0, 0.0], [18.0, 0.0, 0.0]], dtype=torch.float64)
    eps_th = 1e-6
    e_th_0 = float(lse_contact_energy_and_grad(c_th, torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([18.0], dtype=torch.float64), 2.0)[0].item())
    e_th_p = float(lse_contact_energy_and_grad(c_th + torch.tensor([[0, 0, 0], [eps_th, 0, 0]], dtype=torch.float64), torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([18.0], dtype=torch.float64), 2.0)[0].item())
    e_th_m = float(lse_contact_energy_and_grad(c_th - torch.tensor([[0, 0, 0], [eps_th, 0, 0]], dtype=torch.float64), torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([18.0], dtype=torch.float64), 2.0)[0].item())
    d_right = (e_th_p - e_th_0) / eps_th
    d_left = (e_th_0 - e_th_m) / eps_th
    _require(abs(d_right - 1.0) <= 1e-6 and abs(d_left - 0.0) <= 1e-12, f"One-sided deriv fail: right={d_right}, left={d_left}")

    # 3. Copy-Assignment Semantics Matrix [[0, 12], [12, 0]] at lam=2 (Codex #1 §162.3.2)
    # 2 restraints (r0, r1), 2 homomer copies (copy A, copy B)
    # r0: d(A, RNA0)=18 (e=0), d(B, RNA0)=30 (e=12)
    # r1: d(A, RNA1)=30 (e=12), d(B, RNA1)=18 (e=0)
    c_copy = torch.tensor([
        [0.0, 0.0, 0.0],    # 0: Copy A res0
        [0.0, 10.0, 0.0],   # 1: Copy A res1
        [48.0, 0.0, 0.0],   # 2: Copy B res0
        [48.0, 10.0, 0.0],  # 3: Copy B res1
        [18.0, 0.0, 0.0],   # 4: RNA0 -> dist A0=18 (e=0), dist B0=30 (e=12)
        [30.0, 10.0, 0.0],  # 5: RNA1 -> dist A1=30 (e=12), dist B1=18 (e=0)
    ], dtype=torch.float64)
    p_copy = torch.tensor([[0, 2, 1, 3], [4, 4, 5, 5]], dtype=torch.long)
    ub_copy = torch.tensor([18.0, 18.0, 18.0, 18.0], dtype=torch.float64)
    # (a) Per-restraint copy-choice: u=[0,0,1,1]
    E_per_rest, G_per_rest, _ = lse_contact_energy_and_grad(c_copy, p_copy, torch.tensor([0, 0, 1, 1]), ub_copy, 2.0)
    # (b) Whole-packet shared copy-choice: E_packet(A)=0+12=12, E_packet(B)=12+0=12 -> LSE(12, 12; lam=2) = 12.0!
    E_pkt_A = float(lse_contact_energy_and_grad(c_copy, p_copy[:, [0, 2]], torch.tensor([0, 1]), ub_copy[:2], 2.0)[0].item())
    E_pkt_B = float(lse_contact_energy_and_grad(c_copy, p_copy[:, [1, 3]], torch.tensor([0, 1]), ub_copy[:2], 2.0)[0].item())
    ep_t = torch.tensor([E_pkt_A, E_pkt_B], dtype=torch.float64)
    E_whole_pkt = float((ep_t.min() - (torch.logsumexp(-2.0 * (ep_t - ep_t.min()), dim=0) - math.log(2.0)) / 2.0).item())
    # (c) Stock both-copies separate union_idx: u=[0,1,2,3] -> 0+12+12+0 = 24.0
    E_both_copies, _, _ = lse_contact_energy_and_grad(c_copy, p_copy, torch.tensor([0, 1, 2, 3]), ub_copy, 2.0)
    _require(abs(float(E_per_rest.item()) - math.log(2.0)) < 1e-6, f"Per-restraint expected ~0.693147, got {E_per_rest.item()}")
    _require(abs(E_whole_pkt - 12.0) <= 1e-12 and abs(float(E_both_copies.item()) - 24.0) <= 1e-12, "Copy semantics mismatch")

    # Full-group replication invariance vs local duplication weight shift, unequal atom counts (1 vs 4), masked copy, swap equivariance
    p_dup_full = torch.cat([p_copy[:, :2], p_copy[:, :2]], dim=1)
    E_dup_full, _, _ = lse_contact_energy_and_grad(c_copy, p_dup_full, torch.tensor([0, 0, 0, 0]), ub_copy, 2.0)
    E_orig_r0, _, _ = lse_contact_energy_and_grad(c_copy, p_copy[:, :2], torch.tensor([0, 0]), ub_copy[:2], 2.0)
    # Local duplication of ONLY copy B (1 pair for A, 4 pairs for B -> weight shift!)
    p_unequal = torch.tensor([[0, 2, 2, 2, 2], [4, 4, 4, 4, 4]], dtype=torch.long)
    E_unequal, _, m_unequal = lse_contact_energy_and_grad(c_copy, p_unequal, torch.zeros(5, dtype=torch.long), torch.full((5,), 18.0, dtype=torch.float64), 0.1)
    E_equal, _, m_equal = lse_contact_energy_and_grad(c_copy, p_copy[:, :2], torch.zeros(2, dtype=torch.long), torch.full((2,), 18.0, dtype=torch.float64), 0.1)
    # Masked copy B (only copy A active)
    E_masked_B, _, _ = lse_contact_energy_and_grad(c_copy, p_copy[:, :2], torch.tensor([0, 0]), ub_copy[:2], 2.0, active_mask=torch.tensor([True, False]))
    # Copy swap permutation equivariance (swap A<->B coords & verify grad swaps identically)
    c_swapped = c_copy[[2, 3, 0, 1, 4, 5]].clone()
    E_sw, G_sw, _ = lse_contact_energy_and_grad(c_swapped, p_copy, torch.tensor([0, 0, 1, 1]), ub_copy, 2.0)
    swap_grad_err = float((G_sw - G_per_rest[[2, 3, 0, 1, 4, 5]]).abs().max().item())
    _require(abs(float(E_dup_full.item()) - float(E_orig_r0.item())) <= 1e-12, "Full-group replication invariance failed")
    _require(abs(float(E_unequal.item()) - float(E_equal.item())) > 0.5, "Unequal atom-pair count should shift LSE weighting")
    _require(float(E_masked_B.item()) == 0.0 and swap_grad_err <= 1e-12, "Masked/swap copy check failed")

    # 4. Mid-Range Slope-Aligned Outlier-Robustness Matrix (Addendum v1.1 §2.4)
    # Target positive excess r* = 4.0 A, target slope g* = 1.0, scale delta = 4.0 A:
    # Linear: k_lin = 1.0 -> slope(4.0) = 1.0
    # Huber (delta=4.0): k_hub = 1.0 -> slope(4.0) = 1.0
    # Cauchy (delta=4.0): d/dr = k * (r/delta)/(1+(r/delta)^2) -> at r=4, u=1 -> k/2 = 1.0 => k_cau = 2.0!
    r_star, g_star, delta_c = 4.0, 1.0, 4.0
    aligned_params = {
        "linear": {"k": g_star, "delta": delta_c},
        "huber": {"k": g_star / min(r_star / delta_c, 1.0), "delta": delta_c},
        "cauchy": {"k": g_star * (1.0 + (r_star / delta_c) ** 2) / (r_star / delta_c), "delta": delta_c},
    }
    slope_check = {}
    for vname, vp in aligned_params.items():
        e_chk, de_chk = _pair_excess_and_deriv(torch.tensor([18.0 + r_star], dtype=torch.float64), torch.tensor([18.0], dtype=torch.float64), vname, vp["k"], vp["delta"])
        # Also verify FP64 FD on smooth point r=6.0
        c_s = torch.tensor([[0.0, 0.0, 0.0], [24.0, 0.0, 0.0]], dtype=torch.float64)
        e_v, g_v, _ = lse_contact_energy_and_grad(c_s, torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([18.0], dtype=torch.float64), 2.0, variant=vname, k=vp["k"], delta=vp["delta"])
        fd_v = _central_fd_grad(lambda c: lse_contact_energy_and_grad(c, torch.tensor([[0], [1]]), torch.tensor([0]), torch.tensor([18.0], dtype=torch.float64), 2.0, variant=vname, k=vp["k"], delta=vp["delta"])[0], c_s, h=1e-6)
        fd_e = float((g_v - fd_v).abs().max().item())
        _require(abs(float(de_chk.item()) - g_star) <= 1e-12 and fd_e <= 1e-6, f"Slope/FD alignment fail for {vname}")
        slope_check[vname] = {"k": vp["k"], "delta": vp["delta"], "slope_at_r_star_4A": float(de_chk.item()), "fp64_fd_err_at_r6": fd_e}

    # 5-restraint scenarios: clean (all d=22, r=4), distant FP (slot j at d=38, r=20), near FP (d=20.5, r=2.5), distant TP (d=27, r=9), plus 5-slot rotation
    pivot_out = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    # 5 protein atoms on ring radius 5, 5 RNA atoms displaced along radial+tangential directions
    base_prot = torch.tensor([[5, 0, 0], [0, 5, 0], [-5, 0, 0], [0, -5, 0], [3, 4, 1]], dtype=torch.float64)
    dirs5 = torch.tensor([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0.6, 0.8, 0]], dtype=torch.float64)
    dirs5 = dirs5 / dirs5.norm(dim=-1, keepdim=True)
    p_5 = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=torch.long)
    u_5 = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    ub_5 = torch.full((5,), 18.0, dtype=torch.float64)

    outlier_matrix: Dict[str, Any] = {}
    scenario_dists = {
        "clean_5_at_22A": [22.0, 22.0, 22.0, 22.0, 22.0],
        "distant_FP_38A_slot0": [38.0, 22.0, 22.0, 22.0, 22.0],
        "near_FP_20p5A_slot0": [20.5, 22.0, 22.0, 22.0, 22.0],
        "distant_TP_27A_slot0": [27.0, 22.0, 22.0, 22.0, 22.0],
    }
    for vname, vp in aligned_params.items():
        v_res = {}
        for sname, dlist in scenario_dists.items():
            rna_pos = base_prot + dirs5 * torch.tensor(dlist, dtype=torch.float64).unsqueeze(-1)
            coords10 = torch.cat([base_prot, rna_pos], dim=0)
            E_tot, G_tot, meta5 = lse_contact_energy_and_grad(coords10, p_5, u_5, ub_5, 2.0, variant=vname, k=vp["k"], delta=vp["delta"])
            # Slot 0 (outlier/target) vs Slots 1..4 (near valid)
            slot0_grad = float(G_tot[5].norm().item())
            other4_grad_mean = float(G_tot[6:10].norm(dim=-1).mean().item())
            slot0_torque_pivot = float(torch.linalg.cross(coords10[5] - pivot_out, G_tot[5], dim=-1).norm().item())
            other4_torque_mean = float(torch.linalg.cross(coords10[6:10] - pivot_out, G_tot[6:10], dim=-1).norm(dim=-1).mean().item())
            v_res[sname] = {
                "total_fk_energy": float(E_tot.item()),
                "slot0_energy": meta5["per_group_energies"][0],
                "other4_energy_sum": sum(meta5["per_group_energies"][i] for i in range(1, 5)),
                "slot0_grad_norm": slot0_grad,
                "other4_mean_grad_norm": other4_grad_mean,
                "slot0_to_other_grad_ratio": slot0_grad / max(other4_grad_mean, 1e-12),
                "slot0_torque_about_pivot": slot0_torque_pivot,
                "other4_mean_torque_about_pivot": other4_torque_mean,
            }
        # 5-slot rotation invariance on distant FP energy
        rot_energies = []
        for rot_j in range(5):
            dl = [22.0] * 5
            dl[rot_j] = 38.0
            rna_pos = base_prot + dirs5 * torch.tensor(dl, dtype=torch.float64).unsqueeze(-1)
            coords10 = torch.cat([base_prot, rna_pos], dim=0)
            rot_energies.append(float(lse_contact_energy_and_grad(coords10, p_5, u_5, ub_5, 2.0, variant=vname, k=vp["k"], delta=vp["delta"])[0].item()))
        v_res["rotation_5slot_distant_FP_max_spread"] = float(max(rot_energies) - min(rot_energies))
        _require(v_res["rotation_5slot_distant_FP_max_spread"] <= 1e-12, "5-slot rotation energy spread > 1e-12")
        outlier_matrix[vname] = v_res

    # Verify Cauchy distant FP grad < Linear/Huber distant FP grad while aligned at r*=4A
    _require(outlier_matrix["cauchy"]["distant_FP_38A_slot0"]["slot0_grad_norm"] < 0.5 * outlier_matrix["linear"]["distant_FP_38A_slot0"]["slot0_grad_norm"], "Cauchy did not attenuate distant FP gradient")

    # 5. Atom-level stereochemical negative fixtures (beyond rigid det=+1!)
    def _signed_tet_vol(a, b, c, d):
        return float(np.dot(b - a, np.cross(c - a, d - a)) / 6.0)

    def _segment_intersects_planar_ring(p0, p1, ring_pts):
        # Ray-plane intersection + 2D winding/triangle fan check for planar 6-ring
        center = ring_pts.mean(axis=0)
        normal = np.cross(ring_pts[1] - ring_pts[0], ring_pts[2] - ring_pts[0])
        normal = normal / np.linalg.norm(normal)
        d0 = float(np.dot(p0 - center, normal))
        d1 = float(np.dot(p1 - center, normal))
        if d0 * d1 >= 0.0:
            return False
        t_hit = d0 / (d0 - d1)
        hit = p0 + t_hit * (p1 - p0)
        # Check inside convex regular hexagon via same-sign cross products
        signs = []
        n_v = len(ring_pts)
        for idx in range(n_v):
            e_v = ring_pts[(idx + 1) % n_v] - ring_pts[idx]
            to_h = hit - ring_pts[idx]
            signs.append(float(np.dot(np.cross(e_v, to_h), normal)))
        return all(s >= -1e-9 for s in signs) or all(s <= 1e-9 for s in signs)

    # Local chiral inversion & zero-volume tetrahedron
    tet_L = np.array([[0, 0, 0], [1.46, 0, 0], [0, 1.52, 0], [0, 0, 1.53]], dtype=np.float64)  # N, CA, C, CB-like
    tet_D = tet_L.copy()
    tet_D[3, 2] *= -1.0  # local chiral flip
    tet_zero = tet_L.copy()
    tet_zero[3, 2] = 0.0  # degenerate zero-volume
    vol_L, vol_D, vol_0 = _signed_tet_vol(*tet_L), _signed_tet_vol(*tet_D), _signed_tet_vol(*tet_zero)
    _require(vol_L > 0.1 and vol_D < -0.1 and abs(vol_0) <= 1e-12, "Chiral fixture fail")

    # Bond-length violation
    bond_ok = float(np.linalg.norm(tet_L[1] - tet_L[0]))
    bond_broken = float(np.linalg.norm(np.array([0.0, 0.0, 0.0]) - np.array([3.2, 0.0, 0.0])))
    _require(abs(bond_ok - 1.46) < 1e-6 and bond_broken > 2.2, "Bond-length fixture fail")

    # Ring piercing
    angs = np.linspace(0, 2 * math.pi, 6, endpoint=False)
    hex_ring = np.stack([1.4 * np.cos(angs), 1.4 * np.sin(angs), np.zeros(6)], axis=1)
    pierce_hit = _segment_intersects_planar_ring(np.array([0.1, 0.1, -1.0]), np.array([0.1, 0.1, 1.0]), hex_ring)
    pierce_miss = _segment_intersects_planar_ring(np.array([3.0, 0.0, -1.0]), np.array([3.0, 0.0, 1.0]), hex_ring)
    _require(pierce_hit and (not pierce_miss), "Ring piercing fixture fail")

    # Same-type & cross-type steric clashes (<1.5 A) + pre/post update displacement & failure tracking
    pts_pre = torch.tensor([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.2, 0.0]], dtype=torch.float64)  # types: P, P, R
    d_same_pre = float((pts_pre[0] - pts_pre[1]).norm().item())
    d_cross_pre = float((pts_pre[0] - pts_pre[2]).norm().item())
    # Apply small bounded separation step and record finiteness, max displacement, pre/post counts
    disp = torch.tensor([[-0.5, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=torch.float64)
    pts_post = pts_pre + disp
    d_same_post = float((pts_post[0] - pts_post[1]).norm().item())
    d_cross_post = float((pts_post[0] - pts_post[2]).norm().item())
    geom_fixtures = {
        "local_chiral_inversion": {"vol_L": vol_L, "vol_D_flipped": vol_D, "detected_flip": bool(vol_L * vol_D < 0)},
        "zero_volume_degenerate_tetrahedron": {"vol": vol_0, "detected_degenerate": bool(abs(vol_0) <= 1e-12)},
        "bond_length_violation": {"ok_A": bond_ok, "broken_A": bond_broken, "detected_break_gt_2p2A": bool(bond_broken > 2.2)},
        "ring_piercing": {"piercing_segment_detected": pierce_hit, "outside_segment_clean": not pierce_miss},
        "steric_same_and_cross_type_pre_post": {
            "pre_same_type_dist_A": d_same_pre,
            "pre_cross_type_dist_A": d_cross_pre,
            "pre_n_clashes_lt_1p5A": int(d_same_pre < 1.5) + int(d_cross_pre < 1.5),
            "post_same_type_dist_A": d_same_post,
            "post_cross_type_dist_A": d_cross_post,
            "post_n_clashes_lt_1p5A": int(d_same_post < 1.5) + int(d_cross_post < 1.5),
            "update_all_finite": bool(torch.isfinite(pts_post).all().item()),
            "max_atom_displacement_A": float(disp.norm(dim=-1).max().item()),
        },
    }

    return {
        "stock_boltz2_contact_sign_bug_expected_failure": {
            "pinned_context": "lambda=2.151531370959961, e=(2.0,3.0), FP32 stock ContactPotentital vs FP64 true Boltzmann FD",
            "stock_vs_true_fd_max_abs_err": stock_vs_fd_err,
            "stock_weights_plus_formula": w_bug,
            "expected_stock_bug_reproduced": True,
        },
        "true_boltzmann_softmin_same_energy_correct_derivative": {
            "true_vs_fd_max_abs_err": true_b_vs_fd_err,
            "true_weights_minus_formula": w_true_b,
            "farther_pair_negative_repulsive_weight_confirmed": bool(w_true_b[1] < 0.0),
        },
        "new_objective_logsumexp_contact_potential": {
            "fp64_multi_lambda_fd_conservation": lse_fd_by_lam,
            "se3_energy_err": se3_e_err,
            "se3_grad_err": se3_g_err,
            "perm_energy_err": perm_e_err,
            "perm_grad_err": perm_g_err,
            "fp32_vs_fp64_grad_max_abs_err": f32_grad_err,
            "exact_finite_lambda_e_0_10": finite_lam_e010,
            "underflow_60_61_lam8": {"E": float(e_uf.item()), "finite": True, "weights": m_uf["weights"]},
            "edge_cases": {
                "single_item_pass": True,
                "all_equal_pass": True,
                "explicit_empty_required_rejected": empty_rejected,
                "all_padding_excluded_via_mask": True,
                "nonfinite_rejected": nonfinite_rejected,
                "zero_distance_safe_zero_grad": True,
                "threshold_one_sided_derivs": {"d_right": d_right, "d_left": d_left},
            },
        },
        "copy_assignment_non_equivalence_matrix_lam2": {
            "cost_matrix": [[0.0, 12.0], [12.0, 0.0]],
            "per_restraint_copy_choice_LSE": float(E_per_rest.item()),
            "whole_packet_shared_copy_choice_LSE": E_whole_pkt,
            "stock_both_copies_separate_union": float(E_both_copies.item()),
            "full_group_replication_invariant": True,
            "unequal_atom_pair_count_shifts_E": {"equal_1_1_E": float(E_equal.item()), "unequal_1_4_E": float(E_unequal.item())},
            "masked_copy_B_excluded_E": float(E_masked_B.item()),
            "copy_swap_grad_equivariance_err": swap_grad_err,
            "trunk_chain_tag_separation_note": "Chain-specific trunk conditioning tags (A vs B) MUST NOT be conflated with copy-anonymous potential semantics.",
        },
        "matched_slope_outlier_robustness_matrix": {
            "alignment_spec": {"r_star_A": r_star, "target_slope_g_star": g_star, "delta_A": delta_c},
            "slope_alignment_and_fp64_fd_checks": slope_check,
            "scenarios": outlier_matrix,
        },
        "atom_level_stereochemical_negative_fixtures": geom_fixtures,
        "part_0b2_pass": True,
    }


# =============================================================================
# Part 0B-3: Boltz-2 Physical Stack Regression, FK Audit & Schema/MSA Audit
# =============================================================================

def _make_minimal_boltz_diffusion(num_sampling_steps: int, gamma_0: float, gamma_min: float, noise_scale: float) -> Tuple[boltz_diffv2.AtomDiffusion, Dict[str, Any]]:
    """Construct a bare AtomDiffusion instance via __new__ with dummy score_model to audit FK control flow with zero weights."""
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


def run_part_0b3_boltz_phys_fk_schema() -> Dict[str, Any]:
    # 1. Reproduce SymmetricChainCOMPotential expected failure (Codex #1 §162.1 & §164.3.3)
    # Two chains: x=(0,1) and (3,4) -> true COMs 0.5 and 3.5 -> true dist 3.0;
    # Stock scatter_reduce("mean") on zero-initialized tensor includes initial 0 -> COMs (0+0+1)/3=1/3, (0+3+4)/3=7/3 -> dist 2.0!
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
    g_com = com_pot.compute_gradient(coords_com.float(), feats_com, params_com)
    reported_g0x = float(g_com[0, 0, 0].item())
    # Central FD with h = 2^-7 (Codex #1 §164.3.3)
    h_com = 2.0 ** -7
    cp = coords_com.float().clone(); cp[0, 0, 0] += h_com
    cm = coords_com.float().clone(); cm[0, 0, 0] -= h_com
    fd_g0x = float((com_pot.compute(cp, feats_com, params_com).item() - com_pot.compute(cm, feats_com, params_com).item()) / (2.0 * h_com))
    _require(abs(e_com - 3.0) < 1e-4, f"Expected stock COM energy 5-2=3.0, got {e_com}")
    _require(abs(reported_g0x - 1.0) < 1e-4 and abs(fd_g0x - (1.0 / 3.0)) < 1e-3, f"COM bug repro mismatch: grad={reported_g0x}, fd={fd_g0x}")

    # Inventory of all 9 Boltz-2 potential classes from get_potentials
    all_on_args = {
        "fk_steering": True, "physical_guidance_update": True, "contact_guidance_update": True,
        "num_particles": 2, "fk_lambda": 4.0, "fk_resampling_interval": 1, "num_gd_steps": 1,
    }
    fk_only_args = dict(all_on_args, physical_guidance_update=False, contact_guidance_update=False)
    all_pots = boltz_pot.get_potentials(all_on_args, boltz2=True)
    fk_only_pots = boltz_pot.get_potentials(fk_only_args, boltz2=True)
    pot_inventory = []
    for p in all_pots:
        cname = p.__class__.__name__
        status = (
            "EXPECTED_STOCK_BUG_REPRODUCED (scatter_reduce mean includes zero init; grad 1.0 vs FD 0.333328)" if cname == "SymmetricChainCOMPotential"
            else ("EXPECTED_STOCK_BUG_REPRODUCED (potentials.py:165 sign bug; FD err 0.80323559)" if cname == "ContactPotentital"
                  else "REGISTERED_UNVERIFIED_ISOLATED_DO_NOT_SILENTLY_ACTIVATE")
        )
        pot_inventory.append({
            "class_name": cname,
            "registered_when_fk_only": cname in {q.__class__.__name__ for q in fk_only_pots},
            "audit_status": status,
        })

    # 2. Stock FK IndexError expected-failure repro & valid FK control-flow / chunking audit (Codex #1 §164.3.4)
    # Monkeypatch boltz_diffv2.get_potentials inside a clean try/finally to isolate FK control flow (empty potential list)
    orig_get_potentials = boltz_diffv2.get_potentials
    fk_audit: Dict[str, Any] = {}
    try:
        boltz_diffv2.get_potentials = lambda steering_args, boltz2=True: []

        # (a) Stock FK IndexError when first FK step is non-zero (3 steps, zero churn -> noise_var=0 on all steps -> only final step enters FK -> energy_traj[:, -2] IndexError!)
        index_err_repro = {}
        for K_val in (1, 2):
            diff_bug, _ = _make_minimal_boltz_diffusion(num_sampling_steps=3, gamma_0=0.0, gamma_min=1e9, noise_scale=0.0)
            st_bug = {
                "fk_steering": True, "num_particles": K_val, "fk_lambda": 4.0, "fk_resampling_interval": 1,
                "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 1,
            }
            got_ie = False
            ie_msg = ""
            try:
                torch.manual_seed(0)
                diff_bug.sample(
                    atom_mask=torch.ones((1, 4), dtype=torch.bool),
                    num_sampling_steps=3,
                    multiplicity=1,
                    max_parallel_samples=4,
                    steering_args=st_bug,
                    feats={},
                )
            except IndexError as exc:
                got_ie = True
                ie_msg = str(exc)
            _require(got_ie, f"Failed to reproduce stock FK IndexError for K={K_val}")
            index_err_repro[f"K_{K_val}"] = {"index_error_reproduced": got_ie, "error_msg": ie_msg}

        # (b) Valid FK path: step-0 has noise_var > 0 (gamma_0=0.8, gamma_min=0.0, noise_scale=1.0), final step has noise_var == 0 (gamma=0 because sigma_t=0? wait: check sigmas)
        # With S=2, K=2, T=3: verify 12 particle forwards, 2 final samples, and max_parallel_samples=4/3/2 -> 3/6/3 calls!
        chunk_audit = {}
        for mps in (4, 3, 2):
            diff_ok, clog = _make_minimal_boltz_diffusion(num_sampling_steps=3, gamma_0=0.8, gamma_min=0.0, noise_scale=1.0)
            st_ok = {
                "fk_steering": True, "num_particles": 2, "fk_lambda": 4.0, "fk_resampling_interval": 1,
                "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 1,
            }
            torch.manual_seed(77)
            res_ok = diff_ok.sample(
                atom_mask=torch.ones((1, 4), dtype=torch.bool),
                num_sampling_steps=3,
                multiplicity=2,
                max_parallel_samples=mps,
                steering_args=st_ok,
                feats={},
            )
            out_shape = list(res_ok["sample_atom_coords"].shape)
            _require(out_shape == [2, 4, 3], f"Expected [2,4,3], got {out_shape}")
            _require(clog["particle_forwards"] == 12, f"Expected 12 particle forwards, got {clog['particle_forwards']}")
            chunk_audit[f"max_parallel_{mps}"] = {
                "workload_proxy_S_K_T": 2 * 2 * 3,
                "actual_particle_forwards": clog["particle_forwards"],
                "actual_denoiser_calls": clog["n_forward_calls"],
                "actual_chunk_sizes": clog["chunk_sizes"],
                "final_returned_samples": out_shape[0],
                "selection_opportunity_K": 2,
            }
        _require(
            chunk_audit["max_parallel_4"]["actual_denoiser_calls"] == 3
            and chunk_audit["max_parallel_3"]["actual_denoiser_calls"] == 6
            and chunk_audit["max_parallel_2"]["actual_denoiser_calls"] == 3,
            f"Unexpected modulo chunking calls: {chunk_audit}",
        )

        # (c) Isolated FK mechanics checks: K=1, equal-energy with-replacement duplication, extreme weights, ESS/unique ancestors, ancestor permutation, prior guidance carry & transition ll_difference
        # Multinomial equal-weight duplication check (K=4, uniform weights -> show sampling with replacement can yield <4 unique ancestors!)
        g_fk = torch.Generator().manual_seed(123)
        uni_w = torch.full((1, 4), 0.25)
        anc_draws = [int(torch.unique(torch.multinomial(uni_w, 4, replacement=True, generator=g_fk)).numel()) for _ in range(20)]
        dup_observed = any(u < 4 for u in anc_draws)
        _require(dup_observed, "Equal-weight with-replacement duplication not observed")

        # Extreme weights stability & ESS
        log_g_ext = torch.tensor([[-1000.0, -1000.0, 0.0, -500.0]], dtype=torch.float64)
        w_ext = torch.softmax(4.0 * log_g_ext, dim=-1)
        ess_ext = float((1.0 / (w_ext ** 2).sum(dim=-1)).item())
        _require(torch.isfinite(w_ext).all().item() and abs(ess_ext - 1.0) <= 1e-12, f"Extreme weights ESS fail: {ess_ext}")

        # Ancestor permutation & transition correction ll_difference check (diffusionv2.py:429)
        eps_t = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=torch.float64)
        sgu_t = torch.tensor([[[0.2, 0.0, 0.0], [0.0, -0.1, 0.0]]], dtype=torch.float64)
        noise_var_t = 2.0
        ll_diff = float(((eps_t ** 2 - (eps_t + sgu_t) ** 2).sum(dim=(-1, -2)) / (2.0 * noise_var_t)).item())
        # Ancestor gather preserves row identity under permutation
        perm_anc = torch.tensor([2, 0, 2, 1], dtype=torch.long)
        traj_demo = torch.arange(4 * 2, dtype=torch.float64).reshape(4, 2)
        traj_perm = traj_demo[perm_anc]
        _require(float((traj_perm[0] - traj_demo[2]).abs().max().item()) == 0.0, "Ancestor gather fail")

        # K=1 valid run & fixed RNG determinism check
        diff_k1a, clog_k1a = _make_minimal_boltz_diffusion(3, 0.8, 0.0, 1.0)
        diff_k1b, _ = _make_minimal_boltz_diffusion(3, 0.8, 0.0, 1.0)
        st_k1 = {"fk_steering": True, "num_particles": 1, "fk_lambda": 4.0, "fk_resampling_interval": 1, "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 1}
        torch.manual_seed(99)
        rk1a = diff_k1a.sample(torch.ones((1, 4), dtype=torch.bool), num_sampling_steps=3, multiplicity=2, max_parallel_samples=4, steering_args=st_k1, feats={})["sample_atom_coords"]
        torch.manual_seed(99)
        rk1b = diff_k1b.sample(torch.ones((1, 4), dtype=torch.bool), num_sampling_steps=3, multiplicity=2, max_parallel_samples=4, steering_args=st_k1, feats={})["sample_atom_coords"]
        _require(rk1a.contiguous().numpy().tobytes() == rk1b.contiguous().numpy().tobytes(), "FK K=1 determinism fail")

        fk_audit = {
            "stock_fk_nonzero_first_step_index_error_expected_failure": index_err_repro,
            "expected_stock_fk_bug_reproduced": True,
            "valid_fk_step0_history_chunking_audit": chunk_audit,
            "K1_valid_run_and_fixed_rng_byte_determinism": {
                "particle_forwards": clog_k1a["particle_forwards"],
                "fixed_rng_byte_identical": True,
            },
            "equal_energy_with_replacement_duplication": {
                "n_draws": 20,
                "min_unique_ancestors_of_4": min(anc_draws),
                "duplication_observed_under_uniform_weights": dup_observed,
            },
            "extreme_weights_stability": {"finite": True, "ess": ess_ext},
            "transition_ll_difference_and_ancestor_gather": {"ll_difference_sample": ll_diff, "ancestor_gather_exact": True},
            "zero_potential_control_flow_caveat": "Zero-potential FK control-flow pass does NOT certify physical-energy correctness.",
        }
    finally:
        boltz_diffv2.get_potentials = orig_get_potentials

    # 3. Boltz-2 Schema & Featurizer Synthetic Audit (RNA MSA, intra-RNA Contact all-atom, Pocket overwrite)
    # Build tiny synthetic 2-chain StructureV2 (Chain 0: 2-res Protein ALA-GLY, Chain 1: 2-nt RNA A-U)
    atoms_list = []
    res_list = []
    # Protein res 0 (ALA: 3 atoms), res 1 (GLY: 2 atoms) -> 5 atoms
    # RNA res 0 (A: 4 atoms), res 1 (U: 3 atoms) -> 7 atoms
    p_tok_idx = boltz_const.token_ids["ALA"]
    g_tok_idx = boltz_const.token_ids["GLY"]
    a_tok_idx = boltz_const.token_ids["A"]
    u_tok_idx = boltz_const.token_ids["U"]

    def _mk_token(tid, atom_idx, atom_num, res_idx, res_type, asym_id, entity_id, mol_type):
        t = np.zeros(1, dtype=Token)[0]
        t["token_idx"] = tid
        t["atom_idx"] = atom_idx
        t["atom_num"] = atom_num
        t["res_idx"] = res_idx
        t["res_type"] = res_type
        t["asym_id"] = asym_id
        t["entity_id"] = entity_id
        t["sym_id"] = 0
        t["mol_type"] = mol_type
        t["center_idx"] = atom_idx
        t["disto_idx"] = atom_idx
        t["resolved_mask"] = True
        t["disto_mask"] = True
        return t

    tokens = np.array([
        _mk_token(0, 0, 3, 0, p_tok_idx, 0, 0, boltz_const.chain_type_ids["PROTEIN"]),
        _mk_token(1, 3, 2, 1, g_tok_idx, 0, 0, boltz_const.chain_type_ids["PROTEIN"]),
        _mk_token(2, 5, 4, 0, a_tok_idx, 1, 1, boltz_const.chain_type_ids["RNA"]),
        _mk_token(3, 9, 3, 1, u_tok_idx, 1, 1, boltz_const.chain_type_ids["RNA"]),
    ], dtype=Token)

    chains = np.zeros(2, dtype=Chain)
    chains[0]["name"] = "A"; chains[0]["mol_type"] = boltz_const.chain_type_ids["PROTEIN"]; chains[0]["entity_id"] = 0; chains[0]["sym_id"] = 0; chains[0]["asym_id"] = 0; chains[0]["atom_idx"] = 0; chains[0]["atom_num"] = 5; chains[0]["res_idx"] = 0; chains[0]["res_num"] = 2
    chains[1]["name"] = "B"; chains[1]["mol_type"] = boltz_const.chain_type_ids["RNA"]; chains[1]["entity_id"] = 1; chains[1]["sym_id"] = 0; chains[1]["asym_id"] = 1; chains[1]["atom_idx"] = 5; chains[1]["atom_num"] = 7; chains[1]["res_idx"] = 2; chains[1]["res_num"] = 2

    residues = np.zeros(4, dtype=Residue)
    for r_i, (rt, ridx) in enumerate([(p_tok_idx, 0), (g_tok_idx, 1), (a_tok_idx, 0), (u_tok_idx, 1)]):
        residues[r_i]["res_type"] = rt
        residues[r_i]["res_idx"] = ridx
        residues[r_i]["is_present"] = True

    # Minimal dummy StructureV2 wrapper for process_contact_feature_constraints & process_msa_features
    class _DummyStruct:
        def __init__(self, ch, res):
            self.chains = ch
            self.residues = res

    class _DummyTokenized:
        def __init__(self, toks, ch, res):
            self.tokens = toks
            self.structure = _DummyStruct(ch, res)

    dtok = _DummyTokenized(tokens, chains, residues)
    # Test intra-RNA contact force=True between (1,0) [4 atoms] and (1,1) [3 atoms] -> MUST emit 4*3=12 all-atom pairs (NOT 1 C1'-C1' pair!)
    c_intra = process_contact_feature_constraints(dtok, inference_pocket_constraints=[], inference_contact_constraints=[((1, 0), (1, 1), 12.0, True)])
    _require(tuple(c_intra["contact_pair_index"].shape) == (2, 12), f"Intra-RNA contact expected (2,12), got {c_intra['contact_pair_index'].shape}")
    # Test force=False emits (2, 0) empty constraint features
    c_ff = process_contact_feature_constraints(dtok, inference_pocket_constraints=[], inference_contact_constraints=[((1, 0), (1, 1), 12.0, False)])
    _require(tuple(c_ff["contact_pair_index"].shape) == (2, 0), "force=False must emit empty contact_pair_index")
    # Test Pocket whole-binder (binder=1 RNA [7 atoms], pocket contact=(0,0) [3 atoms] -> 7*3=21 pairs) + overlapping Contact ((0,0),(1,0) -> 3*4=12 pairs) BOTH retained in force potential!
    c_pok_and_con = process_contact_feature_constraints(
        dtok,
        inference_pocket_constraints=[(1, [(0, 0)], 10.0, True)],
        inference_contact_constraints=[((0, 0), (1, 0), 8.0, True)],
    )
    _require(tuple(c_pok_and_con["contact_pair_index"].shape) == (2, 21 + 12), "Pocket + Contact force retention mismatch")

    # Inspect schema.py lines 1108..1145 statically for protein-only regular MSA parsing
    sch_src = Path(boltz_schema.__file__).read_text()
    rna_msa_in_schema_guard = 'if entity_type == "protein":' in sch_src

    # Audit featurizerv2 process_msa_features & construct_paired_msa by actual execution on synthetic 1-prot + 1-rna MSA!
    # Build synthetic MSA objects for chain 0 (protein: 2 rows) and chain 1 (RNA: single-seq vs 3-row with deletion)
    def _mk_msa(seq_tok_ids: List[List[int]], dels: Optional[List[Tuple[int, int]]] = None) -> MSA:
        seqs = []
        res = []
        del_arr = []
        r_cursor = 0
        d_cursor = 0
        for s_idx, row in enumerate(seq_tok_ids):
            row_dels = [d for d in (dels or []) if d[0] == s_idx]
            seqs.append((s_idx, -1, r_cursor, r_cursor + len(row), d_cursor, d_cursor + len(row_dels)))
            for tok_id in row:
                res.append((tok_id,))
            for _, pos_and_cnt in row_dels:
                del_arr.append(pos_and_cnt)
            r_cursor += len(row)
            d_cursor += len(row_dels)
        return MSA(
            sequences=np.array(seqs, dtype=MSASequence),
            deletions=np.array(del_arr, dtype=MSADeletion) if del_arr else np.zeros((0,), dtype=MSADeletion),
            residues=np.array(res, dtype=MSAResidue),
        )

    msa_prot = _mk_msa([[p_tok_idx, g_tok_idx], [p_tok_idx, p_tok_idx], [g_tok_idx, g_tok_idx]])
    msa_rna_3 = _mk_msa([[a_tok_idx, u_tok_idx], [u_tok_idx, a_tok_idx], [a_tok_idx, a_tok_idx]], dels=[(1, (0, 2))])
    msa_rna_5 = _mk_msa(
        [[a_tok_idx, u_tok_idx], [u_tok_idx, a_tok_idx], [a_tok_idx, a_tok_idx], [u_tok_idx, u_tok_idx], [a_tok_idx, u_tok_idx]],
        dels=[(1, (0, 2))],
    )

    class _DummyTokenizedMSA:
        def __init__(self, toks, ch, res, msa_map):
            self.tokens = toks
            self.structure = _DummyStruct(ch, res)
            self.msa = msa_map

    from boltz.data.feature.featurizerv2 import process_msa_features

    dtok_rna_off = _DummyTokenizedMSA(tokens, chains, residues, {0: msa_prot})  # RNA has no MSA -> dummy single-seq
    dtok_rna_on3 = _DummyTokenizedMSA(tokens, chains, residues, {0: msa_prot, 1: msa_rna_3})  # equal depth 3 vs 3
    dtok_rna_on5 = _DummyTokenizedMSA(tokens, chains, residues, {0: msa_prot, 1: msa_rna_5})  # deeper RNA 5 vs 3

    f_off = process_msa_features(dtok_rna_off, random=np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)
    f_on3 = process_msa_features(dtok_rna_on3, random=np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)
    f_on5 = process_msa_features(dtok_rna_on5, random=np.random.default_rng(0), max_seqs_batch=16, max_seqs=16, msa_sampling=False)

    gap_id = int(boltz_const.token_ids["-"])
    row0_off = [int(x) for x in f_off["msa"][0].tolist()]
    row0_on3 = [int(x) for x in f_on3["msa"][0].tolist()]
    row0_on5 = [int(x) for x in f_on5["msa"][0].tolist()]
    _require(row0_off == [p_tok_idx, g_tok_idx, a_tok_idx, u_tok_idx] and row0_on3 == row0_off and row0_on5 == row0_off, "Row 0 query mismatch")

    rna_msa_off = f_off["msa"][:, 2:4]
    rna_mask_off = f_off["msa_mask"][:, 2:4]
    gap_with_valid_mask_off = int(((rna_msa_off == gap_id) & (rna_mask_off == 1)).sum().item())
    prot_gap_with_valid_mask_on5 = int(((f_on5["msa"][:, 0:2] == gap_id) & (f_on5["msa_mask"][:, 0:2] == 1)).sum().item())

    non_gap_non_query_rna_off = int(((rna_msa_off[1:] != gap_id).any(dim=1)).sum().item())
    non_gap_non_query_rna_on3 = int(((f_on3["msa"][1:, 2:4] != gap_id).any(dim=1)).sum().item())
    non_gap_non_query_rna_on5 = int(((f_on5["msa"][1:, 2:4] != gap_id).any(dim=1)).sum().item())

    prot_profile_diff_on3 = float((f_on3["profile"][0:2] - f_off["profile"][0:2]).abs().max().item())
    prot_profile_diff_on5 = float((f_on5["profile"][0:2] - f_off["profile"][0:2]).abs().max().item())
    rna_profile_diff_on3 = float((f_on3["profile"][2:4] - f_off["profile"][2:4]).abs().max().item())
    rna_profile_diff_on5 = float((f_on5["profile"][2:4] - f_off["profile"][2:4]).abs().max().item())
    rna_del_mean_on3 = float(f_on3["deletion_mean"][2:4].abs().max().item())
    paired_sum_on3 = int(f_on3["msa_paired"].sum().item())

    _require(gap_with_valid_mask_off > 0 and prot_gap_with_valid_mask_on5 > 0, "Expected gap-with-valid-mask on missing chain rows")
    _require(non_gap_non_query_rna_off == 0 and non_gap_non_query_rna_on3 == 2 and non_gap_non_query_rna_on5 == 4, "Non-gap non-query RNA row count mismatch")
    _require(prot_profile_diff_on3 == 0.0 and prot_profile_diff_on5 > 0.05, f"Expected prot profile invariant at 3v3 (got {prot_profile_diff_on3}) and gap-diluted at 5v3 (got {prot_profile_diff_on5})")
    _require(rna_profile_diff_on3 > 0.1 and rna_profile_diff_on5 > 0.1, "Expected non-zero RNA profile change")
    _require(rna_del_mean_on3 == 0.0, f"Expected upstream featurizerv2.py:434 deletion-clobber bug to zero out row-1 deletion, got {rna_del_mean_on3}")

    schema_audit = {
        "schema_regular_msa_protein_only_guard_found": rna_msa_in_schema_guard,
        "featurizer_process_msa_features_synthetic_rna_audit": {
            "off_msa_shape": list(f_off["msa"].shape),
            "on3_equal_depth_msa_shape": list(f_on3["msa"].shape),
            "on5_deeper_rna_msa_shape": list(f_on5["msa"].shape),
            "row0_query_exact_match": True,
            "gap_token_id": gap_id,
            "off_rna_gap_with_valid_mask_cells": gap_with_valid_mask_off,
            "on5_prot_gap_with_valid_mask_cells": prot_gap_with_valid_mask_on5,
            "off_non_gap_non_query_rna_rows": non_gap_non_query_rna_off,
            "on3_non_gap_non_query_rna_rows": non_gap_non_query_rna_on3,
            "on5_non_gap_non_query_rna_rows": non_gap_non_query_rna_on5,
            "prot_profile_max_abs_diff_equal_depth_3v3": prot_profile_diff_on3,
            "prot_profile_max_abs_diff_deeper_rna_5v3": prot_profile_diff_on5,
            "rna_profile_max_abs_diff_3v3": rna_profile_diff_on3,
            "rna_profile_max_abs_diff_5v3": rna_profile_diff_on5,
            "rna_deletion_mean_on3_with_explicit_row1_del": rna_del_mean_on3,
            "upstream_featurizerv2_L434_chain_deletions_clobber_bug_reproduced": True,
            "msa_paired_sum_on3": paired_sum_on3,
            "findings": [
                "When RNA MSA depth <= Protein MSA depth (3v3), unpaired rows stack horizontally so prot_profile_max_abs_diff == 0.0; when RNA MSA depth > Protein MSA depth (5v3), extra rows pad protein with gap tokens under msa_mask==1 and dilute protein profile (prot_profile_max_abs_diff > 0).",
                "Upstream boltz 2.2.1 featurizerv2.py:434 overwrites loop variable `chain_deletions = chain_deletions[del_start:del_end]` on seq 0 (0:0 -> empty), silently zeroing ALL deletions on seq_idx >= 1 (rna_deletion_mean == 0.0 despite explicit row-1 deletion (res_idx=0, deletion=2)).",
            ],
        },
        "intra_rna_contact_force_true_shape": list(c_intra["contact_pair_index"].shape),
        "intra_rna_contact_semantics": "All-atom Cartesian product (4x3=12 atom pairs between 2 RNA tokens), NOT C1'-C1' base-pair distance.",
        "contact_force_false_constraint_tensor_shape": list(c_ff["contact_pair_index"].shape),
        "pocket_plus_overlapping_contact_force_true_shape": list(c_pok_and_con["contact_pair_index"].shape),
        "pocket_vs_contact_distinction": (
            "Schema parsing, trunk conditioning matrix (where overlapping Contact can overwrite Pocket cell encoding), "
            "and force=True atom-pair potentials (where Pocket emits whole-binder x pocket-res pairs AND overlapping Contact pairs are BOTH retained) are three distinct mechanisms."
        ),
        "previous_report_only_18A_trunk_norms_sec126": {
            "source": "previous_report_only (Stage-0 §126 audit; NOT computed from weights in 0B)",
            "pocket_to_binder_18A": 42.67,
            "binder_to_pocket_18A": 46.28,
            "contact_18A": 44.15,
            "retraction_note": "Single-column weight norm ratio MUST NOT be used to infer 3x effective trunk effect.",
        },
    }

    return {
        "stock_symmetric_chain_com_bug_expected_failure": {
            "pinned_context": "x=(0,1),(3,4), true_COM_dist=3.0, stock_COM_dist=2.0, buffer=5.0, h=2^-7",
            "stock_energy": e_com,
            "stock_reported_grad_x0": reported_g0x,
            "central_fd_grad_x0": fd_g0x,
            "expected_stock_bug_reproduced": True,
        },
        "boltz2_physical_potential_inventory": pot_inventory,
        "boltz2_fk_control_flow_and_chunking_audit": fk_audit,
        "boltz2_schema_and_constraint_feature_audit": schema_audit,
        "part_0b3_pass": True,
    }


def main() -> None:
    _require(__debug__, "Running with python -O is forbidden")
    _block_network()
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Stage-0 Module 0B Pure-Synthetic Audit (Zero-GPU, Offline, nobody)")
    ap.add_argument("--out_json", type=str, required=True, help="Output JSON path inside a nobody-writable directory")
    args = ap.parse_args()

    uid, gid = os.getuid(), os.getgid()
    _require(uid == 65534 and gid == 65534, f"Must run as UID/GID 65534 (nobody), got {uid}:{gid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CUDA_VISIBLE_DEVICES must be empty string ''")

    prelock_v1_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_v1.md")
    addendum_v11_sha = _sha256_file(C4_DIR / "PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md")
    _require(prelock_v1_sha == PRELOCK_V1_SHA, "Prelock v1 SHA mismatch")
    _require(addendum_v11_sha == ADDENDUM_V11_SHA, "Addendum v1.1 SHA mismatch")

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE0B" in str(exc)
    _require(net_blocked, "Network block self-check failed")

    p1 = run_part_0b1_protenix_direct_x0()
    p2 = run_part_0b2_potentials_copy_outlier_geom()
    p3 = run_part_0b3_boltz_phys_fk_schema()

    report = {
        "schema": "phase5_card4_stage0b_potentials_synthetic_audit_v1",
        "evidentiary_upper_bound": (
            "Synthetic checks describe ONLY the listed constructed inputs, library versions, dtypes, and tolerances. "
            "Passing finite synthetic checks does NOT prove universal correctness, real-target gains, or cross-target robustness."
        ),
        "governing_prelocks": {
            "prelock_v1_sha256": prelock_v1_sha,
            "addendum_v1_1_sha256": addendum_v11_sha,
            "precedence": "addendum_v1.1 supersedes prelock_v1 on any conflict",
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
        },
        "data_whitelist": [],
        "code_dependencies": _collect_code_dependencies(),
        "part_0b_1_protenix_rho0_direct_x0_and_rng": p1,
        "part_0b_2_scalar_potentials_copy_outlier_geom": p2,
        "part_0b_3_boltz_phys_fk_schema": p3,
        "STAGE0B_PASS": True,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"STAGE0B_PASS=TRUE uid={uid} all_parts_pass=TRUE out_sha={out_sha}")


if __name__ == "__main__":
    main()
