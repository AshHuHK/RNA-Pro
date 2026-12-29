# Phase 2 Differentiable TFG + Experimental Constraints & Multi-Conformer Prototype (`$HUB/node4090/phase2_tfg_proto/`)

Zero-mutation PyTorch Training-Free Guidance (TFG) engine wrapping frozen `Protenix_v3` diffusion sampling for physical constraints, zero-MSA `RFMcoFold-v3` 2D priors, experimental restraints (SHAPE/DMS, NMR-NOE, SAXS `Rg`, Cryo-EM map), and clash-free multi-conformer distillation.

## Modules
- `energies.py`: 8 differentiable energy kernels (ALL verified by FP64 finite-difference `torch.autograd.gradcheck`):
  - Physical safety: `ClashEnergy` (`<2.05 Å` non-adjacent repulsion), `O3PEnergy` (`[1.52, 1.69] Å` covalent `O3'-P` flat-bottom guard).
  - 2D prior: `RFMv3Pair2DEnergy` (`v3_train_full` zero-MSA `C1'-C1'` + soft-min nucleobase H-bond potential).
  - Pluggable experimental restraints: `NMRDistEnergy`, `SAXSRgEnergy`, `CryoEMMapEnergy`, `ReactivityHintEnergy`.
  - Multi-conformer diversity: `MultiConformerRepulsionEnergy` (SE(3)-invariant inter-sample `C1'` distance-matrix repulsion).
  - `CompositeTFGGuide`: Per-term cosine `sigma` activation windows `[sigma_min, sigma_max]`, strict per-atom L2 clipping & global RMS step cap, optional pure-geometry differentiable polish.
- `sampler_tfg.py`: Clean zero-mutation `sample_diffusion_taped_tfg(...)` (verified `0.0` bitwise parity with unguided RAW when `guide=None`) + `run_multiconformer_branches(...)` geometry-certified distillation pool runner.
- `tests/test_phase2_tfg.py`: Full FP64 `gradcheck` on all 8 kernels + `sigma`-window/clipping + multi-conformer runner test.
- `bench_4xw7_tfg.py`: Controlled live RTX 4090 single-target `4xw7` (`L=127`, `S=5`) 3-arm benchmark (`RAW` vs `RAW + TFG(clash + O3'-P)` vs `RAW + TFG(clash + O3'-P + RFM-v3 2D)`).
