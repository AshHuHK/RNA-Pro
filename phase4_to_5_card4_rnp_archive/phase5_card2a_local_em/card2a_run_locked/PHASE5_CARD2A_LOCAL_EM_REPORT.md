# Phase 5 Card #2A Report: Joint-Pose-Preserving Local Cryo-EM (`H1`) Refinement & Diffusion-Time VJP Guidance

- **Date (UTC)**: 2026-12-28
- **Model Checkpoint**: `Raw protenix-v2.pt` (`2021-09-30` cutoff; SHA `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`)
- **Blind GPU Execution**: OS user `nobody` (`UID 65534`), single H800 80 GiB, external wallclock **`10,887.65 s` (`3.024 GPU-h`)**, `NOBODY_RC=0`, `0` OOM, peak reserved VRAM `16.85–37.81 GiB`
- **Single Locked Root Evaluation**: external wallclock **`1,069.18 s`** (`eval_wall_s = 1059.09 s`), `EVAL_RC=0`
- **Locked Artifact Provenance (SHA-256)**:
  - `local_em_ops.py`: `9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0`
  - `run_phase5_card2a_local_em.py`: `f00307f08d369fccdc4c7de4eaab86972597cb96c0850b9d5320132a1b50a748`
  - `eval_phase5_card2a_local_em.py`: `75403117fe4bc40aae073716b53a611e67e9a542299993e7cef4ea25ee4a71e5`
  - `card2a_halfmap_independence_audit.json`: `00f542507367220f3226eb238e32693f51a63ef6d261bfef091b314a213e1156`
  - `card2a_blind_lock.json`: `5503ce69e87a84dc9e028854112179ecfaa31c95a1af564fffdab1ec91388c0a`
  - `codex2_meta55.json`: `950f6cc205d4b9da8dc75adf672bcaf87d3c9876f597e9ff8f772d882f9fe0cb` (`verified_entries=6`, `9GBZ_same_hand=false`)
  - `card2a_eval_report.json`: `45c4ecb873fa2a5ebfbf01254fae64238d7ca4a3a3cda5b6bf87ddd98cbe6b42`
  - `codex2_pairs55.json`: `cb2dab829b2aadc9ce1e022200d21cbf067d43ad4d34a12533d854310947d3bb` (`60/60` tier × gate × pair 5-state tallies match `card2a_eval_report.json` with `0` mismatches)
- **Sealed Half-Map `H2` Verification (root-only `chmod 0700`, never exposed to `nobody`)**:
  - `8Z1F` (`EMD-39726` H2): `9f835becb7bb99dd01c44dc113b5cdecf1199fd9824fe0a21daa4965c746056e`
  - `8UAU` (`EMD-42071` H2): `a26d057588ec539367ed01d66e611770266a51aa9da032b2b99b6d8d70849d24`
  - `8CBO` (`EMD-16547` H2): `5bfc65ef854c8df32cf7a6c990e886c44687234ac6c4f9c03fccaea0533c6ae1`
  - `9GBZ` (`EMD-51225` H2): `e4b8ec6faf10a2ddf7c69f654e214fb11d8390c7d50b1121d8a2a1200996dca9`
  - `8VZ6` (`EMD-43682`): **`allow_h2_eval = False` strictly enforced (`0/110` non-None `H2` entries)**

---

## 1. Executive Summary (Strict Pre-Locked Tier Separation)

1. **Tier-1 Primary Whole-Complex Independent Half-Maps (`n = 2`: `8Z1F_nhmmer`, `8UAU_nhmmer`; both `tRNA` family)**:
   - **Diffusion-time `DiffVJP_H1_Intact` (real `H1` VJP through intact Protenix denoising `steps 120→180`, followed by `LocalRel v2`) produced a consistent, perturbation-matched, held-out-`H2`-concordant positive signal on BOTH Tier-1 targets**:
     - vs same-path zero-force `J_intact`: **`+0.019262` fixed Top-1 DockQ**, **`+0.014528` 5-sample paired mean (`20/20` paired samples up!)**, **`+0.05214` `H2 (8 Å)`** (`20/20` samples up), **`+0.05060` `H2 (10 Å)`**.
     - vs perturbation-matched Gaussian null `DiffVJP_Gnull_Intact` (`vjp_step_delta_ratio ∈ [0.9883, 1.0457]` on Tier-1): **`+0.020529` fixed Top-1 DockQ**, **`+0.016116` 5-sample paired mean (`19/20` paired samples up; worst `-0.0003`)**, **`+0.05031` `H2 (8 Å)`** (`20/20`), **`+0.04694` `H2 (10 Å)`**.
     - vs `NoMap_LocalRelV2` (Card #1 baseline + `LocalRel v2`): **`+0.014705` fixed Top-1 DockQ**, **`+0.009479` 5-sample paired mean (`14/20` samples up)**; native Top-1 also improves (`+0.0204` vs `NoMap`, `+0.0172` vs `J_intact`, `+0.0200` vs `Gnull`).
     - **Important caveat on `DiffVJP_H1` un-realigned `H2` vs `NoMap`**: absolute un-realigned `H2 CC` of `DiffVJP_H1_Intact` is lower than `NoMap_LocalRelV2` (`-0.06961` at `8 Å`, `-0.05886` at `10 Å`) because `J_intact` rotates `trace_120` into map frame at step 120 (`σ ≈ 18.65 Å`) and never rigidly re-aligns final step-200 coordinates (`J_intact − NoMap` is `-0.12176` at `8 Å`). Real `H1` VJP recovers `+0.05214` of that global drift while simultaneously improving internal RNP interface DockQ above `NoMap`.
   - **Post-hoc `PostHoc_H1_Local` (rigid+elastic `H1` fitting + `LocalRel v2`) was mixed on Tier-1**:
     - Strong gain on `8UAU_nhmmer` (`+0.008355` Top-1, `+0.011293` 10-sample mean, `9/10` wins, `H2 +0.0247` `10/10` vs `NoMap_LocalRelV2`), but split on `8Z1F_nhmmer` (`u` dropped `0.1946→0.1510` with `Fnat 0.265→0.029`, while `v` rose `0.2230→0.2503` passing `v1/v2`, net `-0.008121` Top-1 / `+0.000608` 10-sample mean vs `NoMap` despite `H2 +0.0412` `10/10`).
     - Tier-1 macro vs `NoMap_LocalRelV2`: **`+0.000117` fixed Top-1**, **`+0.005950` 5-sample mean**, **`+0.02860` `H2 (8 Å)`**, **`+0.02574` `H2 (10 Å)`**.
     - **Diagnostic caveat**: `PostHoc_NoEM_Local` and `PostHoc_Gnull_Local` lacked an EM basin and drifted `2.03×–7.35×` farther (`4.15–11.72 Å`) than `PostHoc_H1_Local` (`0.82–3.38 Å`), dropping below `NoMap_LocalRelV2` (`-0.0203` Top-1 on Tier-1). Therefore, `PostHoc_H1` vs `NoMap_LocalRelV2` is the stricter, fairer comparison than `PostHoc_H1` vs drifting `PostHoc_NoEM`/`PostHoc_Gnull`.
   - **Strict Dual-Set Pass Gate (`u AND v` joint pass, `v1` & `v2`) on Tier-1**: **`0/2` vs `0/2` (`added=0, lost=0`)** across all comparisons. Only single-set passes occurred on `8Z1F_nhmmer`: `PostHoc_H1_Local [v]` (`Q=0.250297`, `v1=True, v2=True`) and `DiffVJP_H1_Intact [u]` (`Q=0.231862`, `cl15=0`, `v1=True`, `v2=False` due to `newSN=1`; `[v]` reached `Q=0.229984`, `1.6e-5` below `0.2300`, strictly `False`).
   - **Scope limit**: Tier-1 has **`n = 2` targets, both `tRNA` family** — clean mechanistic proof-of-signal, **not** multi-family generalization.

2. **Tier-2 Flagged Secondary Controls (strictly separated; never pooled into Tier-1)**:
   - **`8CBO_nhmmer`** (shared soft background mask `corner_CC=1.0`, low-start `Q=0.0247`): **zero rescue** (`PostHoc_H1` `0.0233`, `DiffVJP_H1` `0.0180`).
   - **`9GBZ_nhmmer`** (~3× oversized focused sub-lobe, misfolded long RNA `Q=0.0283`, ambiguous `E3` hand picked **`mirrored_x`**, `margin=+0.00056`): **zero rescue** (`PostHoc_H1` `0.0283`, `DiffVJP_H1` `0.0230`).
   - **`9GBZ_cmsearch`** (~3× oversized focused sub-lobe, folded long RNA `Q=0.1514`, clean **`orig`** hand `margin=+0.03482`): **near-null true EM gain** (`DiffVJP_H1 − J_intact = +0.003202` Top-1 / `+0.001938` 5-mean; `DiffVJP_H1 − Gnull = +0.001303` Top-1 / `+0.000043` 5-mean, `4/10` wins vs `Gnull` despite `H2 +0.025` `10/10`; `PostHoc_H1 − NoMap = +0.000946` Top-1 / `-0.004899` 5-mean). Critically, **`+0.018874` (`85.5%`) of `DiffVJP_H1 − NoMap`'s `+0.022076` Top-1 gap came from `J_intact` trajectory variance alone** — validating why same-path `J_intact` is indispensable.

3. **Tier-3 Fidelity-Only Guard (`8VZ6_off_fidelity`, `EMD-43682`, `H2` strictly skipped)**:
   - `NoMap_LocalRelV2`: `0.3015 / 0.2909` (`v1=True/True`, `v2=True/True`, `cl15=0/0`, `newSN=0/0`) — preserves Card #1 fidelity while passing the stricter `v2` gate.
   - `PostHoc_H1_Local`: `0.2912 / 0.2789` (`-0.011178` Top-1 / `+0.000848` 5-mean vs `NoMap`; **retains dual-set `v1=True/True` and `v2=True/True`**; main `>=40`-contact interfaces `A:R/B:S` rose `0.2302/0.2178 → 0.2430/0.2271`, while tiny `8`-contact minor interfaces `A:S/R:B` dipped `0.3728/0.3644 → 0.3394/0.3306`).
   - `DiffVJP_H1_Intact`: `0.3097 / 0.2722` (`0.2910` mean; `-0.005203` Top-1 / `-0.000612` 5-mean vs `NoMap`; **`+0.024224` Top-1 / `8/10` wins vs `J_intact`**; **`+0.010177` Top-1 vs `Gnull`**; **retains dual-set `v1=True/True` and `v2=True/True`**, upgrading both `J_intact` and `DiffVJP_Gnull` from `v2=False/True` to `v2=True/True`, `added=1`; main interfaces rose to `0.2571 / 0.2337`).

4. **`LocalRel v2` Geometry Audit (All 132 Top-1 Structures = 6 Entries × 2 Sets × 11 Arms)**:
   - `Base_raw → NoMap_LocalRelV2` (12 Top-1s): PR `<1.5 Å` **`75 → 0`**, PR `<2.0 Å` **`221 → 5`**, `new_same_nonlocal_<1.5 Å` **`0 → 0`**, `ΔQ ∈ [-0.001991, +0.000100]` (`mean |ΔQ| = 0.000308`).
   - All 36 `PostHoc_*` Top-1s: **`cl15 = 0`, `cl20 = 0`, `newSN = 0`** (`36/36` spotless!).
   - All 36 `Intact` diffusion Top-1s (`J_intact`, `DiffVJP_H1`, `DiffVJP_Gnull`): raw→rel reduced PR `<1.5 Å` **`238 → 0`**, PR `<2.0 Å` **`708 → 29`**, and non-Base same-type non-local `<1.5 Å` **`122 → 7` (`94.3%` reduction)** (`mean |ΔQ| ∈ [0.000947, 0.002301]`).
   - Across **all 132/132 Top-1 structures**: **`0` backbone breaks (`CN`/`OP`), `0` chirality flips (protein/RNA), `0` new ring piercings**.

---

## 2. Integrity, Parity & Perturbation-Matching Audit

| Entry | Tier | EMDB | Hand (`orig` vs `mir` CC, margin) | Card #1 Replay Max Diff (`u/v`) | `G_zero` Parity Max Diff (`u/v`) | `Base_raw` Card #1 DockQ Drift (`u/v`) | `VJP` `sd_ratio` (`Gnull/H1`, `u/v`) | `PostHoc` `move_ratio` (`Gnull/H1`, `u/v`) | Pre-Unblind Rigid Max Err (`Å`) | Wall (`s`) / Peak VRAM (`GiB`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `8Z1F_nhmmer` | Tier-1 Primary | `EMD-39726` | `orig` (`0.6136/0.5297`, `+0.0839`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.0e0 / -1.0e-6` | `1.0457 / 1.0385` | `3.080 / 2.308` | `4.61e-5` | `1948.0 / 19.55` |
| `8UAU_nhmmer` | Tier-1 Primary | `EMD-42071` | `orig` (`0.5927/0.5019`, `+0.0908`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.0e0 / 0.0e0` | `1.0089 / 0.9883` | `2.033 / 2.194` | `5.92e-5` | `1185.6 / 22.73` |
| `8CBO_nhmmer` | Tier-2 Softmask | `EMD-16547` | `orig` (`0.7857/0.6296`, `+0.1561`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.0e0 / 0.0e0` | `0.9394 / 0.9282` | `6.695 / 7.353` | `3.23e-5` | `3822.1 / 37.81` |
| `9GBZ_nhmmer` | Tier-2 Focused (Uniform) | `EMD-51225` | **`mirrored_x` (`ambig=True`)** (`0.3773/0.3779`, `+0.0006`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.0e0 / 0.0e0` | `1.1350 / 1.1158` | `5.783 / 4.907` | `3.14e-5` | `1188.8 / 16.87` |
| `9GBZ_cmsearch` | Tier-2 Focused (Sens.) | `EMD-51225` | `orig` (`0.4230/0.3882`, `+0.0348`) | `0.00 / 0.00` | `0.00 / 0.00` | `0.0e0 / +1.0e-6` | `1.0899 / 1.0865` | `3.624 / 3.463` | `3.60e-5` | `1191.7 / 16.85` |
| `8VZ6_off_fidelity` | Tier-3 Fidelity (No `H2`) | `EMD-43682` | `orig` (`0.6418/0.4882`, `+0.1536`) | `0.00 / 0.00` | `0.00 / 0.00` | `+1.0e-6 / 0.0e0` | `0.9378 / 0.9666` | `4.263 / 6.262` | `3.84e-5` | `1474.1 / 31.06` |

- Additional checks: `vjp_dx_ratio_gnull_over_h1 = 1.0000` on `12/12` sets; `0/720` VJP fallback sample-steps; `0` deadzone floor hits across all `PostHoc_H1` runs; `0.0` out-of-bounds density fraction on all `base` and `den120` poses.
- **Handedness coupling note**: On `9GBZ` (`EMD-51225`), misfolded `9GBZ_nhmmer` had near-zero `E3` hand margin (`+0.00056`, `ambig=True`, picked `mirrored_x`), whereas properly folded `9GBZ_cmsearch` cleanly locked `orig` (`+0.03482`, `ambig=False`).
- **Realized `PostHoc` displacement (`rmsd_vs_init_A`, mean across 5 samples, `u/v`)**:
  - `PostHoc_H1_Local`: `8Z1F 2.31/3.00`, `8UAU 3.12/2.84`, `8CBO 0.92/0.82`, `9GBZ_nhmmer 1.61/1.95`, `9GBZ_cmsearch 3.00/3.38`, `8VZ6 1.49/1.02 Å` (explicit rigid params well within `6 Å / 20°` box, `elast_rms = 0.04–0.08 Å`).
  - `PostHoc_NoEM_Local`: `4.15–9.09 Å`; `PostHoc_Gnull_Local`: `6.04–11.72 Å` (unanchored basin drift causing `ph_move_ratio = 2.03×–7.35×`).

---

## 3. Pre-Locked Tier Summaries (Direct from `card2a_eval_report.json` & `codex2_pairs55.json`)

### 3.1 Tier-1 Primary Whole-Complex Independent (`8Z1F_nhmmer`, `8UAU_nhmmer`; `n = 2`, both `tRNA`)

| Contrast | Mean `ΔfixTop1 Q` | LOO (`drop 8Z1F` / `drop 8UAU`) | Mean `Δ5m Q` | Paired 10-Sample Wins (`8Z1F` / `8UAU`) | Mean `ΔH2 (8 Å)` (Top-1) | Mean `ΔH2 (10 Å)` (Top-1) | Dual Pass `v1` (`add/lost/bp/bf/miss`) | Dual Pass `v2` (`add/lost/bp/bf/miss`) |
|---|---:|---|---:|---|---:|---:|---|---|
| `NoMap_LocalRelV2 − Base_raw` | `-0.000484` | — | `-0.001301` | — | `+0.00024` | `+0.00028` | — | — |
| `PostHoc_NoEM − NoMap_LocalRelV2` | `-0.020272` | — | `-0.013587` | — | `-0.08721` | `-0.07376` | — | — |
| `PostHoc_H1 − PostHoc_NoEM` | `+0.020389` | `+0.023713` / `+0.017065` | `+0.019537` | `6/10` / `10/10` | `+0.11582` | `+0.09951` | `0/0/0/2/0` | `0/0/0/2/0` |
| `PostHoc_H1 − PostHoc_Gnull` | `+0.015129` | `+0.028532` / `+0.001726` | `+0.020230` | `6/10` / `10/10` | `+0.13656` | `+0.12079` | `0/0/0/2/0` | `0/0/0/2/0` |
| **`PostHoc_H1 − NoMap_LocalRelV2`** | **`+0.000117`** | `+0.008355` / `-0.008121` | **`+0.005950`** | `5/10` / `9/10` | **`+0.02860`** | **`+0.02574`** | `0/0/0/2/0` | `0/0/0/2/0` |
| `J_intact − NoMap_LocalRelV2` | `-0.004556` | — | `-0.005050` | — | `-0.12176` | `-0.10946` | — | — |
| **`DiffVJP_H1 − J_intact`** | **`+0.019262`** | **`+0.009534` / `+0.028989`** | **`+0.014528`** | **`10/10` / `10/10`** | **`+0.05214`** | **`+0.05060`** | `0/0/0/2/0` | `0/0/0/2/0` |
| **`DiffVJP_H1 − DiffVJP_Gnull`** | **`+0.020529`** | **`+0.003473` / `+0.037586`** | **`+0.016116`** | **`10/10` / `9/10`** | **`+0.05031`** | **`+0.04694`** | `0/0/0/2/0` | `0/0/0/2/0` |
| **`DiffVJP_H1 − NoMap_LocalRelV2`** | **`+0.014705`** | `+0.007275` / `+0.022133` | **`+0.009479`** | `8/10` / `6/10` | `-0.06961`* | `-0.05886`* | `0/0/0/2/0` | `0/0/0/2/0` |
| `DiffVJP_H1 − PostHoc_H1` | `+0.014587` | `-0.001079` / `+0.030253` | `+0.003528` | `4/10` / `4/10` | `-0.09822`* | `-0.08461`* | — | — |

*\*Un-realigned `H2` map-frame offset inherited from `J_intact` (`-0.12176` at `8 Å`), of which `DiffVJP_H1` recovers `+0.05214` (`20/20` samples up vs both `J_intact` and `DiffVJP_Gnull`).*

- **Native Top-1 sensitivity on Tier-1**: `DiffVJP_H1_Intact` native Top-1 = `0.2301` (`8Z1F`) / `0.1804` (`8UAU`), mean **`0.2052`** vs `J_intact` `0.1881` (`+0.0172`), `DiffVJP_Gnull` `0.1852` (`+0.0200`), and `NoMap_LocalRelV2` `0.1848` (`+0.0204`).

### 3.2 Tier-2 Flagged Secondary Controls & Tier-3 Fidelity Guard

| Entry & Tier | `PostHoc_H1 − NoMap` (`ΔTop1` / `Δ5m` / `ΔH2_8` / `ΔH2_10`) | `DiffVJP_H1 − J_intact` (`ΔTop1` / `Δ5m` / `ΔH2_8` / `ΔH2_10`) | `DiffVJP_H1 − Gnull` (`ΔTop1` / `Δ5m` / `ΔH2_8` / `ΔH2_10`) | `DiffVJP_H1 − NoMap` (`ΔTop1` / `Δ5m`) | `v1` / `v2` Dual Pass (`NoMap` / `PostHoc_H1` / `DiffVJP_H1`) |
|---|---|---|---|---|---|
| `8CBO_nhmmer` (Tier-2 Softmask Low-Start) | `-0.001428` / `+0.000102` / `+0.00592` / `+0.00402` | `+0.000334` / `+0.000073` / `+0.02410` / `+0.03240` | `-0.004922` / `-0.001435` / `+0.02633` / `+0.03416` | `-0.006667` / `-0.002375` | `F/F/F` / `F/F/F` |
| `9GBZ_nhmmer` (Tier-2 Focused Uniform, `mirrored_x`) | `+0.000028` / `-0.000018` / `+0.00671` / `+0.00668` | `-0.003729` / `-0.000589` / `+0.01044` / `+0.01098` | `-0.000007` / `+0.000026` / `+0.01082` / `+0.01088` | `-0.005348` / `-0.001155` | `F/F/F` / `F/F/F` |
| `9GBZ_cmsearch` (Tier-2 Focused Sens., `orig`) | `+0.000946` / `-0.004899` / `+0.00830` / `+0.00775` | `+0.003202` / `+0.001938` / `+0.02216` / `+0.02341` | `+0.001303` / `+0.000043` / `+0.02126` / `+0.02162` | `+0.022076`* / `+0.003602` | `F/F/F` / `F/F/F` |
| `8VZ6_off_fidelity` (Tier-3 Fidelity, **No `H2`**) | `-0.011178` / `+0.000848` / `SKIP` / `SKIP` | `+0.024224` / `+0.007903` / `SKIP` / `SKIP` | `+0.010177` / `-0.001234` / `SKIP` / `SKIP` | `-0.005203` / `-0.000612` | **`T/T/T`** / **`T/T/T`** (`DiffVJP_H1` adds `+1` `v2` over `J_intact` & `Gnull`) |

*\*On `9GBZ_cmsearch`, `+0.018874` of `+0.022076` already occurred in zero-force `J_intact − NoMap`.*

---

## 4. Per-Entry Arm Tables (Fixed Top-1 `u/v`, 5-Sample Mean `u/v`, Best-5 `u/v`, Geometry, `H1/H2`)

### 4.1 `8Z1F_nhmmer` (`Tier-1`, `EMD-39726`, `hand=orig`, single interface `T:A (n=34)`)

| Arm | Fixed Top-1 `u / v` (Mean) | 5-Mean `u / v` (Mean) | Best-5 `u / v` | Top-1 `Fnat` `u / v` | Top-1 `cl15` / `newSN` | `v1` / `v2` (`u/v`) | `H2 (8 Å)` `u / v` | `H2 (10 Å)` `u / v` |
|---|---|---|---|---|---|---|---|---|
| `Base_raw` | `0.1946 / 0.2230` (`0.2088`) | `0.2114 / 0.2094` (`0.2104`) | `0.2364 / 0.2230` | `0.265 / 0.324` | `6/4` / `0/0` | `0/0` / `0/0` | `0.5999 / 0.6069` | `0.6436 / 0.6523` |
| `NoMap_LocalRelV2` | `0.1946 / 0.2230` (`0.2088`) | `0.2095 / 0.2094` (`0.2094`) | `0.2364 / 0.2230` | `0.265 / 0.324` | `0/0` / `0/0` | `0/0` / `0/0` | `0.6001 / 0.6072` | `0.6437 / 0.6526` |
| `PostHoc_NoEM_Local` | `0.1572 / 0.2100` (`0.1836`) | `0.2031 / 0.2005` (`0.2018`) | `0.2476 / 0.2101` | `0.176 / 0.294` | `0/0` / `0/0` | `0/0` / `0/0` | `0.5229 / 0.5389` | `0.5835 / 0.5956` |
| `PostHoc_H1_Local` | `0.1510 / 0.2503` (`0.2007`) | `0.1956 / 0.2244` (`0.2100`) | `0.2754 / 0.2503` | `0.029 / 0.206` | `0/0` / `0/0` | `0/1` / `0/1` | `0.6265 / 0.6533` | `0.6693 / 0.6986` |
| `PostHoc_Gnull_Local` | `0.1863 / 0.2116` (`0.1989`) | `0.2173 / 0.1991` (`0.2082`) | `0.2770 / 0.2116` | `0.265 / 0.235` | `0/0` / `0/0` | `0/0` / `0/0` | `0.4431 / 0.4931` | `0.5072 / 0.5505` |
| `J_intact_raw` | `0.1914 / 0.2125` (`0.2020`) | `0.1890 / 0.2127` (`0.2009`) | `0.2225 / 0.2402` | `0.235 / 0.265` | `14/5` / `5/4` | `0/0` / `0/0` | `0.4075 / 0.4872` | `0.4707 / 0.5489` |
| `J_intact` | `0.1914 / 0.2124` (`0.2019`) | `0.1910 / 0.2107` (`0.2008`) | `0.2225 / 0.2401` | `0.235 / 0.265` | `0/0` / `0/0` | `0/0` / `0/0` | `0.4070 / 0.4872` | `0.4702 / 0.5488` |
| `DiffVJP_H1_Intact_raw` | `0.2319 / 0.2301` (`0.2310`) | `0.2100 / 0.2298` (`0.2199`) | `0.2486 / 0.2699` | `0.294 / 0.265` | `6/5` / `8/6` | `0/0` / `0/0` | `0.4558 / 0.5337` | `0.5203 / 0.5933` |
| **`DiffVJP_H1_Intact`** | **`0.2319 / 0.2300` (`0.2309`)** | **`0.2100 / 0.2298` (`0.2199`)** | **`0.2387 / 0.2698`** | `0.294 / 0.265` | `0/0` / `1/0` | `1/0` / `0/0` | `0.4553 / 0.5336` | `0.5199 / 0.5932` |
| `DiffVJP_Gnull_Intact_raw` | `0.1876 / 0.2088` (`0.1982`) | `0.1808 / 0.2061` (`0.1934`) | `0.2136 / 0.2305` | `0.235 / 0.235` | `4/6` / `7/8` | `0/0` / `0/0` | `0.4004 / 0.4816` | `0.4630 / 0.5461` |
| `DiffVJP_Gnull_Intact` | `0.1877 / 0.1990` (`0.1933`) | `0.1847 / 0.2022` (`0.1935`) | `0.2136 / 0.2305` | `0.235 / 0.235` | `0/0` / `0/1` | `0/0` / `0/0` | `0.4002 / 0.4817` | `0.4626 / 0.5461` |

*Exact 6-decimal `DiffVJP_H1_Intact` Top-1: `u = 0.231862` (`cl15=0, newSN=1` -> `v1=True, v2=False`), `v = 0.229984` (`cl15=0, newSN=0` -> `v1=False, v2=False`, `1.6e-5` below `0.2300`).*

### 4.2 `8UAU_nhmmer` (`Tier-1`, `EMD-42071`, `hand=orig`, `A:R (n=69)` + peptide `S:R (n=6)`)

| Arm | Fixed Top-1 `u / v` (Mean) | `A:R (69)` Top-1 `u / v` | `S:R (6)` Top-1 `u / v` | 5-Mean `u / v` (Mean) | Best-5 `u / v` | Top-1 `cl15` / `newSN` | `H2 (8 Å)` `u / v` | `H2 (10 Å)` `u / v` |
|---|---|---|---|---|---|---|---|---|
| `Base_raw` | `0.1654 / 0.1582` (`0.1618`) | `0.2427 / 0.2092` | `0.0882 / 0.1073` (`Fn=0`) | `0.1627 / 0.1658` (`0.1642`) | `0.1756 / 0.1706` | `6/13` / `0/0` | `0.5866 / 0.5892` | `0.6488 / 0.6495` |
| `NoMap_LocalRelV2` | `0.1655 / 0.1562` (`0.1609`) | `0.2426 / 0.2044` | `0.0885 / 0.1081` (`Fn=0`) | `0.1613 / 0.1639` (`0.1626`) | `0.1731 / 0.1706` | `0/0` / `0/0` | `0.5868 / 0.5894` | `0.6491 / 0.6499` |
| `PostHoc_NoEM_Local` | `0.1544 / 0.1366` (`0.1455`) | `0.2234 / 0.1826` | `0.0855 / 0.0906` (`Fn=0`) | `0.1367 / 0.1494` (`0.1431`) | `0.1551 / 0.1773` | `0/0` / `0/0` | `0.4628 / 0.5101` | `0.5366 / 0.5845` |
| **`PostHoc_H1_Local`** | **`0.1784 / 0.1601` (`0.1692`)** | **`0.2684 / 0.2238`** | `0.0883 / 0.0964` (`Fn=0`) | **`0.1745 / 0.1732` (`0.1739`)** | `0.1865 / 0.1857` | `0/0` / `0/0` | **`0.6018 / 0.6163`** | **`0.6608 / 0.6694`** |
| `PostHoc_Gnull_Local` | `0.1577 / 0.1237` (`0.1407`) | `0.2293 / 0.1556` | `0.0862 / 0.0918` (`Fn=0`) | `0.1327 / 0.1378` (`0.1352`) | `0.1577 / 0.1756` | `0/0` / `0/0` | `0.5200 / 0.4956` | `0.5840 / 0.5733` |
| `J_intact` | `0.1489 / 0.1684` (`0.1586`) | `0.2087 / 0.2407` | `0.0891 / 0.0961` (`Fn=0`) | `0.1520 / 0.1701` (`0.1611`) | `0.1734 / 0.1799` | `0/0` / `0/0` | `0.5260 / 0.4764` | `0.5868 / 0.5515` |
| **`DiffVJP_H1_Intact`** | **`0.1596 / 0.1767` (`0.1682`)** | **`0.2232 / 0.2537`** | `0.0959 / 0.0998` (`Fn=0`) | **`0.1602 / 0.1819` (`0.1711`)** | **`0.1835 / 0.2012`** | `0/0` / `0/0` | `0.5870 / 0.5292` | `0.6442 / 0.6025` |
| `DiffVJP_Gnull_Intact` | `0.1547 / 0.1747` (`0.1647`) | `0.2147 / 0.2502` | `0.0947 / 0.0991` (`Fn=0`) | `0.1578 / 0.1727` (`0.1653`) | `0.1828 / 0.1860` | `0/0` / `0/0` | `0.5422 / 0.4798` | `0.6058 / 0.5575` |

### 4.3 `9GBZ_cmsearch` (`Tier-2 Focused Sensitivity`, `EMD-51225`, `hand=orig`, `B:R (42)` / `C:R (105)` / `C:G (15)`)

| Arm | Fixed Top-1 `u / v` (Mean) | `B:R (42)` `u / v` | `C:R (105)` `u / v` | `C:G (15)` `u / v` | 5-Mean `u / v` (Mean) | `H2 (8 Å)` `u / v` |
|---|---|---|---|---|---|---|
| `Base_raw` | `0.1399 / 0.1629` (`0.1514`) | `0.1276 / 0.1718` | `0.2648 / 0.2873` | `0.0273 / 0.0295` | `0.1660 / 0.1702` (`0.1681`) | `0.3754 / 0.4265` |
| `NoMap_LocalRelV2` | `0.1398 / 0.1617` (`0.1507`) | `0.1276 / 0.1718` | `0.2646 / 0.2837` | `0.0272 / 0.0295` | `0.1664 / 0.1705` (`0.1685`) | `0.3755 / 0.4267` |
| `PostHoc_H1_Local` | `0.1417 / 0.1617` (`0.1517`) | `0.1308 / 0.1850` | `0.2654 / 0.2715` | `0.0288 / 0.0286` | `0.1556 / 0.1715` (`0.1636`) | `0.3832 / 0.4356` |
| `J_intact` | `0.1710 / 0.1683` (`0.1696`) | `0.1680 / 0.1794` | `0.3140 / 0.2949` | `0.0309 / 0.0304` | `0.1726 / 0.1676` (`0.1701`) | `0.2789 / 0.3932` |
| `DiffVJP_H1_Intact` | `0.1719 / 0.1738` (`0.1728`) | `0.1688 / 0.1917` | `0.3159 / 0.2992` | `0.0308 / 0.0304` | `0.1719 / 0.1722` (`0.1721`) | `0.3057 / 0.4108` |
| `DiffVJP_Gnull_Intact` | `0.1689 / 0.1741` (`0.1715`) | `0.1674 / 0.1909` | `0.3084 / 0.3010` | `0.0309 / 0.0305` | `0.1737 / 0.1704` (`0.1720`) | `0.2724 / 0.4016` |

### 4.4 `8VZ6_off_fidelity` (`Tier-3 Fidelity-Only Guard`, `EMD-43682`, `H2=SKIP`)

| Arm | Fixed Top-1 `u / v` (Mean) | Main (`A:R, B:S`, `n=91`) `u / v` | Minor (`A:S, R:B`, `n=8`) `u / v` | 5-Mean `u / v` (Mean) | Top-1 `cl15` / `newSN` | `v1` (`u/v`) | `v2` (`u/v`) |
|---|---|---|---|---|---|---|---|
| `Base_raw` | `0.3015 / 0.2911` (`0.2963`) | `0.2302 / 0.2178` | `0.3728 / 0.3644` | `0.2839 / 0.2795` (`0.2817`) | `5/8` / `0/0` | `0/0` | `0/0` |
| `NoMap_LocalRelV2` | `0.3015 / 0.2909` (`0.2962`) | `0.2302 / 0.2177` | `0.3727 / 0.3642` | `0.2832 / 0.2783` (`0.2808`) | `0/0` / `0/0` | **`1/1`** | **`1/1`** |
| `PostHoc_NoEM_Local` | `0.2799 / 0.2848` (`0.2823`) | `0.2132 / 0.2077` | `0.3466 / 0.3619` | `0.2767 / 0.2764` (`0.2766`) | `0/0` / `0/0` | `1/1` | `1/1` |
| `PostHoc_H1_Local` | `0.2912 / 0.2789` (`0.2850`) | `0.2430 / 0.2271` | `0.3394 / 0.3306` | `0.2855 / 0.2777` (`0.2816`) | `0/0` / `0/0` | **`1/1`** | **`1/1`** |
| `PostHoc_Gnull_Local` | `0.2831 / 0.2793` (`0.2812`) | `0.2002 / 0.1983` | `0.3660 / 0.3602` | `0.2746 / 0.2758` (`0.2752`) | `0/0` / `0/0` | `1/1` | `1/1` |
| `J_intact` | `0.2724 / 0.2611` (`0.2668`) | `0.2351 / 0.2212` | `0.3097 / 0.3011` | `0.2640 / 0.2805` (`0.2722`) | `0/0` / `1/0` | `1/1` | `0/1` |
| **`DiffVJP_H1_Intact`** | **`0.3097 / 0.2722` (`0.2910`)** | **`0.2571 / 0.2337`** | `0.3624 / 0.3108` | `0.2726 / 0.2877` (`0.2801`) | `0/0` / `0/0` | **`1/1`** | **`1/1`** |
| `DiffVJP_Gnull_Intact` | `0.2894 / 0.2723` (`0.2808`) | `0.2536 / 0.2327` | `0.3251 / 0.3118` | `0.2750 / 0.2878` (`0.2814`) | `0/0` / `1/0` | `1/1` | `0/1` |

---

## 5. Mechanistic Interpretation & Scientific Boundaries

1. **Why diffusion-time `DiffVJP_H1` outperformed `PostHoc_H1` on Tier-1 interface geometry**:
   - On `8Z1F`, `PostHoc_H1` optimized `H1` density correlation directly (`H2` rose to `0.6265 / 0.6533`), but without Protenix's structural prior it slid `u` off native contacts (`Fnat 0.265 → 0.029`, `Q 0.1946 → 0.1510`).
   - By contrast, `DiffVJP_H1_Intact` injected `H1` density gradients **through Protenix's intact denoiser VJP (`∇_{x_t} x̂_0`)** at `steps 120→180`, staying on the learned protein-RNA structural manifold and improving **20/20 Tier-1 samples vs `J_intact`** and **19/20 vs perturbation-matched `DiffVJP_Gnull`** (`+0.0205` Top-1, `+0.0161` 5-mean, `H2 +0.0503` `20/20`) while preserving fidelity on `8VZ6` (`v1/v2` dual-pass retained).
2. **Clear boundary of local Cryo-EM refinement**:
   - Local Cryo-EM (`H1` alignment at `t=120` or `t=200`) **cannot** rescue wrong global pockets or misfolded RNA (`8CBO`, `9GBZ_nhmmer` stayed `~0.02`), and its signal attenuates on oversized focused sub-lobe maps (`9GBZ_cmsearch` ~3× extra density).
   - This directly motivates **Phase 5 Card #2B**: testing **`SE(3)`-invariant sparse wet-lab distance-restraint TFG** during early-to-mid diffusion (`steps 80..160`, no map alignment or splitting!) to determine whether sparse cross-linking / CLIP-like restraints can break the global docking / zero-point barrier on zero-RNA-MSA novel RNPs (strictly separated from real experimental validation as a simulated sparse-information benchmark).
