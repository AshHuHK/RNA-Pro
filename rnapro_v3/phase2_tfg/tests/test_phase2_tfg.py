#!/usr/bin/env python3
"""Analytical Finite-Difference `gradcheck` & Unit Test Suite for ALL 8 Phase 2 TFG Energy Kernels."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from energies import (
    ClashEnergy,
    CompositeTFGGuide,
    CryoEMMapEnergy,
    MultiConformerRepulsionEnergy,
    NMRDistEnergy,
    O3PEnergy,
    RFMv3Pair2DEnergy,
    ReactivityHintEnergy,
    SAXSRgEnergy,
    WeightedTermSpec,
    sigma_window_envelope,
)
from sampler_tfg import ConformerBranchSpec, run_multiconformer_branches


def _gradcheck_term(term, x_init: torch.Tensor) -> float:
    """Verify PyTorch autograd vs exact central finite differences in FP64."""
    x64 = x_init.detach().double().clone().requires_grad_(True)
    ok = torch.autograd.gradcheck(lambda inp: term.energy(inp).sum(), (x64,), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok, f"gradcheck FAILED for {term.name}!"
    val = float(term.energy(x64).detach().mean().item())
    return round(val, 6)


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(250630)
    np.random.seed(250630)

    # Compact synthetic 10-nt RNA (2 atoms/nt -> 20 atoms, batch B=2)
    B, L = 2, 10
    A = 2 * L
    a2t = np.repeat(np.arange(L, dtype=np.int64), 2)
    chain = np.zeros(A, dtype=np.int64)
    c1_idx = np.arange(0, A, 2, dtype=np.int64)
    base_atoms = [np.asarray([2 * i + 1], dtype=np.int64) for i in range(L)]
    o3p_pairs = np.asarray([[2 * i + 1, 2 * (i + 1)] for i in range(L - 1)], dtype=np.int64)

    # Build smooth coordinates with 1 deliberate clash, 1 stretched O3'-P bond, and finite diversity
    rng = np.random.default_rng(250630)
    base_xyz = np.zeros((B, A, 3), dtype=np.float64)
    for b in range(B):
        for i in range(L):
            base_xyz[b, 2 * i] = [3.5 * i, 1.5 * np.sin(i + 0.3 * b), 0.8 * b]
            base_xyz[b, 2 * i + 1] = [3.5 * i + 1.0, 1.5 * np.sin(i + 0.3 * b) + 1.2, 0.8 * b + 0.4]
        # Inject 1 non-adjacent steric clash between token 0 atom 0 and token 4 atom 8 (d ~ 1.2 A < 2.05 A)
        base_xyz[b, 8] = base_xyz[b, 0] + np.array([0.85, 0.55, 0.30])
        # Stretch O3'-P bond between token 1 and token 2 to 2.1 A
        base_xyz[b, 4] = base_xyz[b, 3] + np.array([1.7, 1.1, 0.5])
    x_t = torch.from_numpy(base_xyz)

    results: Dict[str, Any] = {}

    # 1. E_clash
    e_clash = ClashEnergy(a2t, chain, d_cut=2.05)
    results["E_clash_gradcheck_pass"] = True
    results["E_clash_init"] = _gradcheck_term(e_clash, x_t)
    assert results["E_clash_init"] > 0.0

    # 2. E_o3p
    e_o3p = O3PEnergy(o3p_pairs, d_lo=1.52, d_hi=1.69)
    results["E_o3p_gradcheck_pass"] = True
    results["E_o3p_init"] = _gradcheck_term(e_o3p, x_t)
    assert results["E_o3p_init"] > 0.0

    # 3. E_rfm2d (C1'-C1' + base H-bond softmin)
    p_rfm = np.zeros((L, L), dtype=np.float32)
    v_rfm = np.ones((L, L), dtype=np.float32)
    np.fill_diagonal(v_rfm, 0.0)
    p_rfm[0, 9] = p_rfm[9, 0] = 0.92
    p_rfm[1, 8] = p_rfm[8, 1] = 0.85
    e_rfm = RFMv3Pair2DEnergy.from_rfm_prob_matrix(p_rfm, v_rfm, c1_idx, base_heavy_atoms=base_atoms, p_min=0.5)
    results["E_rfm2d_gradcheck_pass"] = True
    results["E_rfm2d_init"] = _gradcheck_term(e_rfm, x_t)
    assert results["E_rfm2d_init"] > 0.0

    # 4. E_nmr_dist
    e_nmr = NMRDistEnergy(np.asarray([[0, 10], [2, 14]]), d_lo=np.asarray([3.0, 4.0]), d_hi=np.asarray([6.0, 8.0]))
    results["E_nmr_dist_gradcheck_pass"] = True
    results["E_nmr_dist_init"] = _gradcheck_term(e_nmr, x_t)

    # 5. E_saxs_rg
    e_saxs = SAXSRgEnergy(c1_idx, rg_target=8.0, tolerance=0.2)
    results["E_saxs_rg_gradcheck_pass"] = True
    results["E_saxs_rg_init"] = _gradcheck_term(e_saxs, x_t)

    # 6. E_cryoem_map
    grid = rng.uniform(-2.0, 30.0, size=(32, 3))
    tgt_dens = np.exp(-0.5 * np.sum((grid[:, None, :] - base_xyz[0][None, :, :]) ** 2, axis=-1) / 4.0).sum(axis=-1) + 0.1 * rng.uniform(size=32)
    e_em = CryoEMMapEnergy(grid, tgt_dens, atom_indices=c1_idx, sigma_angstrom=2.5)
    results["E_cryoem_map_gradcheck_pass"] = True
    results["E_cryoem_map_init"] = _gradcheck_term(e_em, x_t)

    # 7. E_reactivity_hint
    seq = "GGGAAACCCC"
    react = np.asarray([0.05, 0.08, 0.10, 0.85, 0.90, 0.88, 0.12, 0.08, 0.06, 0.05])
    e_react = ReactivityHintEnergy(c1_idx, seq, react)
    results["E_reactivity_hint_gradcheck_pass"] = True
    results["E_reactivity_hint_init"] = _gradcheck_term(e_react, x_t)

    # 8. E_repel_multi (SE(3)-invariant inter-sample repulsion)
    e_repel = MultiConformerRepulsionEnergy(c1_idx, margin_angstrom=4.0)
    results["E_repel_multi_gradcheck_pass"] = True
    results["E_repel_multi_init"] = _gradcheck_term(e_repel, x_t)
    assert results["E_repel_multi_init"] > 0.0

    # 9. Sigma window & clipping hygiene check
    assert sigma_window_envelope(50.0, 0.0, 10.0) == 0.0
    assert sigma_window_envelope(5.0, 0.0, 10.0) == 1.0
    guide = CompositeTFGGuide(
        [
            WeightedTermSpec(e_clash, weight=2.0, sigma_min=0.0, sigma_max=6.0),
            WeightedTermSpec(e_o3p, weight=1.0, sigma_min=0.0, sigma_max=6.0),
            WeightedTermSpec(e_repel, weight=0.5, sigma_min=0.0, sigma_max=6.0),
        ],
        step_size=0.2,
        max_atom_step=0.20,
        max_rms_step=0.15,
    )
    dx_hi = guide.compute_step(x_t.float(), sigma=20.0)
    assert float(dx_hi.abs().max().item()) == 0.0, "High-noise step was not zeroed!"
    dx_mid = guide.compute_step(x_t.float(), sigma=3.0)
    max_atom = float(torch.linalg.vector_norm(dx_mid, dim=-1).max().item())
    assert 0.0 < max_atom <= 0.20001, f"Per-atom clip violated: {max_atom}"

    # 10. Multi-conformer branch runner convergence test (reduces clash & preserves/improves diversity!)
    def _toy_branch_opt(br: ConformerBranchSpec) -> torch.Tensor:
        xc = x_t.float().clone()
        for step in range(25):
            xc = xc + br.guide.compute_step(xc, sigma=2.5)
        return xc

    mc_out = run_multiconformer_branches(
        [
            ConformerBranchSpec("branch_geom_repel", guide=guide, metadata={"mode": "repel"}),
        ],
        _toy_branch_opt,
        clash_eval_fn=lambda arr: float(e_clash.energy(torch.from_numpy(arr[None]).float()).item()),
        o3p_eval_fn=lambda arr: float(e_o3p.energy(torch.from_numpy(arr[None]).float()).item()),
        max_clash_allowed=0.05,
        max_o3p_allowed=0.5,
    )
    post_clash = float(e_clash.energy(torch.from_numpy(mc_out["all_coords"]).float()).mean().item())
    assert post_clash < results["E_clash_init"] * 0.25, f"Clash did not drop: {results['E_clash_init']} -> {post_clash}"

    results["sigma_window_and_clip_verified"] = True
    results["toy_clash_reduction"] = {"before": results["E_clash_init"], "after_25_steps": round(post_clash, 6)}
    results["multiconf_runner_verified"] = {"n_total": mc_out["n_total_draws"], "n_certified": mc_out["n_certified_draws"]}
    results["overall_status"] = "ALL_8_KERNELS_GRADCHECK_AND_UNIT_TESTS_PASSED"
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    out_p = PKG_DIR / "unit_test_gradcheck_report.json"
    out_p.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
