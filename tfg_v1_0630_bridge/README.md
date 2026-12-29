# `v1_0630_tfg_bridge_20261227` — Protenix V1-0630 (`R1V2`) TFG Bridge & Anti-Rigidity Sentinel

Production inference-time physical guidance (`v3_tfg_core.py`: PCGrad + Dead-Zone + Per-Modality Norm + Ensemble W2 + RNA-only `Hpolish`) and `Unified Decoder v5` bridge for **`protenix_base_20250630_v1.0.0` + `v2_clean` (`R1V2`)** checkpoints (`armC`, `armF`, and future Stage 1B `T*`).

## Contents
- `V1_0630_TFG_BRIDGE_AND_ANTIRIGIDITY_SENTINEL_REPORT_20261227.md` — Full technical report with exact verification tables & honest boundary conditions.
- `src/v1_0630_tfg_bridge.py` — Unified `V10630TFGHost` wrapper (lossless 100× fast init, strict FP32/no-TF32 lock, RNP-safe `AtomTopology`, 24-ch `cond_2d` builder, 2D-SS & Cross-Replica W2 `ModalityTerm`s).
- `src/test_v1_0630_tfg_preflight.py` — 4/4 zero-guidance bit-equivalence (`0.000e+00 Å`), full VJP `mode='zero'`, and frozen-base (`4,174` tensors) integrity suite.
- `src/run_sentinel_gpu0_mc_rigidity.py` — Anti-Rigidity & Multi-Conformer Steerability Sentinel (`V1-0630 Raw` vs `armC@500` vs `armF@500`).
- `src/run_calib_gpu1_budget_rnp.py` — `budget × stride × Hpolish` calibration grid + unseen historical RNP physical guardrail.
- `src/run_part3_gpu1_real2d_e2e.py` — Real active-2D (`Unified Decoder v5`) unseen RNP closed loop + zero-oracle blind multi-conformer 2D→3D closed loop.
- `eval/*.json` — Complete raw verification artifacts (`preflight_v1_0630_tfg.json`, `sentinel_gpu0_mc_rigidity.json`, `calib_gpu1_budget_rnp.json`, `part3_gpu1_real2d_e2e.json`).
- `SHA256SUMS` — Integrity manifest for all files.

## Key Verified Results
- **Bit-exact parity**: `0.000e+00 Å` (`Raw U`, `armC@500 U`, and `armC@500 mode='zero'` full VJP; `base_intact = True`).
- **Anti-Rigidity Sentinel**: Both `armC@500` (`2.78×` `ex_margin`) and `armF@500` (`2.86×` `ex_margin`) **PASS** the 80% anti-rigidity gate and are **more** TFG-steerable than `V1-0630 Raw` (`RA_S1_rpsO_S15`: `17.94 Å` vs `9.37 Å`; `U5` unsteered diversity `+40%`).
- **Causal `Hpolish`**: `120/120` `<1.5 Å` and `393/393` `<2.0 Å` clashes eliminated to `0` across 96 guided structures with `0.0000` satisfaction loss (`b0.10_s2_hp` / `b0.14_s2_hp` frozen).
- **Active-2D Unseen RNP (`1urn / 2mfe / 4ngb`)**: `3/3` improved `rna_lddt` (`2mfe`: `+3.11 pp`, `complex_lddt +0.99 pp`, `rmsd 1.91 → 1.74 Å`), clashes `10 → 1 (<1.5 Å)` / `42 → 10 (<2.0 Å)`, `O3'-P: 0.0119 → 0.0000`, protein `CA` drift `0.007–0.065 Å`.
