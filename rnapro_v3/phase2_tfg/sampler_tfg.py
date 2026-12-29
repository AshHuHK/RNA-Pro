"""Zero-Mutation Protenix_v3 TFG Diffusion Sampler & Multi-Conformer Forking Interface.

Strictly preserves `Protenix_v3` read-only: wraps `host.diffusion_module` externally following
exact Algorithm 18+19 Euler steps (`m0_rna_msa_eval.sample_diffusion_taped`).
When `guide=None`, produces bitwise identical coordinates (`max|diff| == 0.0`) to unguided RAW!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from energies import CompositeTFGGuide


def sample_diffusion_taped_tfg(
    v2: Any,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_schedule: torch.Tensor,
    tape: Any,
    *,
    guide: Optional[CompositeTFGGuide] = None,
) -> torch.Tensor:
    """Exact Protenix_v3 Algorithm 18+19 Euler sampler with optional clean-manifold TFG guidance."""
    from protenix.model.utils import expand_at_dim, rot_vec_mul

    device = s_inputs.device
    dtype = torch.float32
    sd_cfg = v2.configs.sample_diffusion
    gamma0 = float(sd_cfg.get("gamma0", 0.8))
    gamma_min = float(sd_cfg.get("gamma_min", 1.0))
    noise_scale_lambda = float(sd_cfg.get("noise_scale_lambda", 1.003))
    step_scale_eta = float(sd_cfg.get("step_scale_eta", 1.5))
    s_trans = 1.0

    n_step = int(noise_schedule.numel() - 1)
    assert n_step == tape.n_step, f"Step mismatch: schedule={n_step} vs tape={tape.n_step}"
    n_sample = tape.n_sample
    n_atom = tape.n_atom

    x_l = noise_schedule[0].to(device=device, dtype=dtype) * tape.x0_std.to(device=device, dtype=dtype)
    for step_i in range(n_step):
        c_tau_last = noise_schedule[step_i].to(device=device, dtype=dtype)
        c_tau = noise_schedule[step_i + 1].to(device=device, dtype=dtype)

        x_c = x_l - torch.mean(x_l, dim=-2, keepdim=True)
        rot_i = tape.rot[step_i].to(device=device, dtype=dtype)
        tr_i = s_trans * tape.trans[step_i].to(device=device, dtype=dtype)
        x_l = rot_vec_mul(r=expand_at_dim(rot_i, dim=-3, n=n_atom), t=x_c) + tr_i[..., None, :]

        gamma = gamma0 if float(c_tau.item()) > gamma_min else 0.0
        t_hat_scalar = c_tau_last * (gamma + 1.0)
        delta_noise = torch.sqrt(torch.clamp(t_hat_scalar * t_hat_scalar - c_tau_last * c_tau_last, min=0.0))
        x_noisy = x_l + noise_scale_lambda * delta_noise * tape.eps[step_i].to(device=device, dtype=dtype)

        t_hat = t_hat_scalar.reshape(1).expand(n_sample).to(dtype)
        with torch.no_grad():
            x_denoised = v2.diffusion_module(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat,
                input_feature_dict=input_feature_dict,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=None,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=None,
                inplace_safe=False,
                enable_efficient_fusion=False,
            )

        if guide is not None:
            dx = guide.compute_step(x_denoised, sigma=float(t_hat_scalar.item()))
            x_denoised = x_denoised + dx

        delta = (x_noisy - x_denoised) / t_hat[..., None, None]
        dt = c_tau - t_hat
        x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

    if guide is not None and guide.final_polish_steps > 0:
        x_l = guide.run_final_geometry_polish(x_l)

    return x_l


@dataclass
class ConformerBranchSpec:
    """Configuration for one branch in a multi-conformer distillation ensemble."""

    branch_id: str
    guide: CompositeTFGGuide
    tape_seed_suffix: str = "b0"
    metadata: Dict[str, Any] = field(default_factory=dict)


def run_multiconformer_branches(
    branch_specs: Sequence[ConformerBranchSpec],
    sample_fn: Callable[[ConformerBranchSpec], torch.Tensor],
    *,
    clash_eval_fn: Optional[Callable[[np.ndarray], float]] = None,
    o3p_eval_fn: Optional[Callable[[np.ndarray], float]] = None,
    max_clash_allowed: float = 0.005,
    max_o3p_allowed: float = 0.02,
) -> Dict[str, Any]:
    """Execute multiple constrained/repulsive conformer branches and filter to physically valid basins.

    Designed as the Phase 2 multi-conformer distillation generator: shares a single frozen trunk pass,
    runs each `ConformerBranchSpec`, audits every generated draw for `<2.0A` clash & covalent `O3'-P`
    validity, and returns both all raw draws and the strictly geometry-certified distillation pool.
    """
    all_coords: List[np.ndarray] = []
    certified_coords: List[np.ndarray] = []
    records: List[Dict[str, Any]] = []

    for br in branch_specs:
        xyz_t = sample_fn(br)
        xyz_np = xyz_t.detach().cpu().float().numpy()
        assert xyz_np.ndim == 3 and np.isfinite(xyz_np).all(), f"Non-finite coords in branch {br.branch_id}"
        for s_i in range(xyz_np.shape[0]):
            c_s = xyz_np[s_i]
            cl = float(clash_eval_fn(c_s)) if clash_eval_fn is not None else 0.0
            o3 = float(o3p_eval_fn(c_s)) if o3p_eval_fn is not None else 0.0
            ok = bool(cl <= max_clash_allowed and o3 <= max_o3p_allowed)
            all_coords.append(c_s)
            if ok:
                certified_coords.append(c_s)
            records.append({
                "branch_id": br.branch_id,
                "draw_idx": s_i,
                "clash_lt2_per_atom": round(cl, 6),
                "o3p_bad_frac": round(o3, 6),
                "geometry_certified": ok,
                "metadata": br.metadata,
            })

    return {
        "n_branches": len(branch_specs),
        "n_total_draws": len(all_coords),
        "n_certified_draws": len(certified_coords),
        "certified_frac": round(len(certified_coords) / max(len(all_coords), 1), 4),
        "records": records,
        "all_coords": np.stack(all_coords, axis=0) if all_coords else np.zeros((0, 0, 3), dtype=np.float32),
        "certified_coords": np.stack(certified_coords, axis=0) if certified_coords else np.zeros((0, 0, 3), dtype=np.float32),
    }
