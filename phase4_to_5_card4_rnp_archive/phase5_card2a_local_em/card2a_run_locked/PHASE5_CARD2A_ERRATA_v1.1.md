# Phase 5 Card #2A Errata & Addendum (`v1.1`)

- **Date (UTC)**: 2026-12-28
- **Original Report (preserved untouched)**: `PHASE5_CARD2A_LOCAL_EM_REPORT.md` (SHA-256 `9369911a50e2920ab18351d896303727358edbc9f5e5940d9dd2aca048f4927b`)
- **Locked Data & Evaluation Artifacts (unchanged; no GPU rerun and no `H2` reopen)**:
  - `card2a_blind_lock.json`: `5503ce69e87a84dc9e028854112179ecfaa31c95a1af564fffdab1ec91388c0a`
  - `card2a_eval_report.json`: `45c4ecb873fa2a5ebfbf01254fae64238d7ca4a3a3cda5b6bf87ddd98cbe6b42`
  - `codex2_meta55.json`: `950f6cc205d4b9da8dc75adf672bcaf87d3c9876f597e9ff8f772d882f9fe0cb`
  - `codex2_pairs55.json`: `cb2dab829b2aadc9ce1e022200d21cbf067d43ad4d34a12533d854310947d3bb`
- **Independent Audits Incorporated**:
  - Codex #1 §59 (`work_codex1/p5_2a_review_2b_design.md`, SHA `679b71b450f1e7b3bfc226f6265815bf645cb378b59e54c7146757bef96b8702`)
  - Codex #2 §57 (`work_codex2/phase5_2a_audit57.md`, SHA `125a31cfd52ea2b3c22fd472aadeee0a1f6a0b4647501ad21ed7d6c044d91393`)
- **Audit Consensus**: All locked SHAs, all 660 evaluated predictions, all 60 `Base_raw` Card #1 zero-drift & full-atom `det=+1` rigid checks (`<= 5.92e-5 Å`, `|ΔQ| <= 1e-6`), all 110 `8VZ6` skipped `H2` fields, and all 60/60 stratified 5-state tallies verified with zero discrepancies. The six corrections below fix wording, schedule precision, one table entry, and diagnostic denominators in the original report without altering any locked data.

---

## Erratum 1: Actual VJP Guidance Window, `G-null` Definition & Step-Level Diagnostics
- **Correction to §1 and §5**: The original report wrote `steps 120→180`. As implemented in `protenix_card2_engine.py:590,626-643`, diffusion branches after zero-based step `120` (schedule `σ_120 = 18.649`, denoiser input `t_hat_120 = 33.568`, cached trace enters the next step), continues through steps `121..199`, and applies VJP guidance **only on the 12 even steps `122, 124, ..., 144`** (steps `145..199` are free native denoising).
- **`G-null` terminology**: `G-null` is **amplitude-preserving Fourier phase-scrambled `H1`** (preserving the original 3D power spectrum), not generic Gaussian white noise.
- **Step-level denominators**: Each VJP intervention arm (`H1` and `G-null`) comprises `6 entries × 2 sets × 5 samples × 12 steps = 720` guided sample-steps (`1,440` total across both arms). Logged `0` fallbacks reflects zero recorded zero-step-delta proxies (not a blanket guarantee against every numerical edge case). While set-mean `vjp_step_delta_ratio` (`Gnull/H1`) is `0.9883–1.0457` on Tier-1 (`0.9282–1.1350` across all 12 sets), per-step 5-sample ratios span `0.8674–1.2408` on Tier-1.

## Erratum 2: DockQ Three-Term Decomposition & Strongest Counterexample (`PostHoc` 20/20 `Fnat` Drop)
- **Primary Pass-Gate & Strict Continuous Verdict**: On Tier-1 (`n = 2`, both `tRNA` family: `8Z1F_nhmmer`, `8UAU_nhmmer`), dual-set strict pass-gate (`v1` and `v2`) net gain is **`0/2` for both `PostHoc_H1_Local` and `DiffVJP_H1_Intact`**. Under the pre-locked strict continuous diagnostic (`strict_all_controls_and_both_h2_bands_diag`), Tier-1 is **`DiffVJP_H1 = 0/2`** (fails `H2` vs `NoMap`) and **`PostHoc_H1 = 1/2`** (`8UAU` only). Neither route establishes net rescue.
- **Strongest counterexample (`PostHoc_H1_Local − NoMap_LocalRelV2`)**: Across all `20` paired Tier-1 samples, `PostHoc_H1_Local` improved BOTH `H2` bands (`8 Å` & `10 Å`) and `LRMSD` on **`20/20`** pairs, yet **`Fnat` decreased on `20/20` pairs** (20-sample mean `ΔFnat = -0.089173`). On fixed Top-1 structures, native contact hits fell on `8Z1F` (`u/v: 9/11 → 1/7` out of `34`, including `v` which crossed `Q=0.2503` via `LRMSD`) and on `8UAU` main interface `A:R` (`21/16 → 19/11` out of `69`; peptide `S:R` remained `0/6`; fixed Top-1 `ΔiRMSD = +0.1886 Å` worse).
- **Direct per-interface DockQ 3-term decomposition on Tier-1** (reconstructed directly from sample interfaces, max residual `<= 1.15e-6`; `FixTop1` = 4 pairs, `All20` = 20 pairs):

| Tier-1 Comparison | FixTop1 `ΔFnat/3` | FixTop1 `ΔiRMSD_term` | FixTop1 `ΔLRMSD_term` | FixTop1 `ΔQ` | All20 `ΔFnat/3` | All20 `ΔiRMSD_term` | All20 `ΔLRMSD_term` | All20 `ΔQ` (`Q` wins) | All20 `Fnat` (`w/t/l`) | All20 `H2 8Å/10Å` wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `PostHoc_H1 − NoMap` | **`-0.033639`** | `+0.002001` | `+0.031756` | `+0.000117` | **`-0.029724`** | `+0.000637` | `+0.035038` | `+0.005950` (`14/20`) | **`0/0/20`** | `20/20` / `20/20` |
| `DiffVJP_H1 − NoMap` | **`-0.004263`** | `+0.000680` | `+0.018288` | `+0.014705` | **`-0.005136`** | `+0.001320` | `+0.013295` | `+0.009479` (`14/20`) | `6/6/8` (raw `-0.015409`) | `1/20` / `1/20` |
| `DiffVJP_H1 − J_intact` | `+0.005506` | `+0.000883` | `+0.012873` | `+0.019261` | `+0.002437` | `+0.000383` | `+0.011709` | `+0.014528` (`20/20`) | `8/11/1` | `20/20` / `20/20` |
| `DiffVJP_H1 − DiffVJP_Gnull` | `+0.007353` | `+0.000862` | `+0.012314` | `+0.020530` | `+0.003787` | `+0.000778` | `+0.011552` | `+0.016117` (`19/20`) | `8/12/0` | `20/20` / `20/20` |

- **Interpretation correction**: Most of `DiffVJP_H1`'s continuous DockQ gain vs `J_intact` (`+0.011709 / +0.014528`) and vs `NoMap` (`+0.013295 / +0.009479`) comes from **`LRMSD` improvement**, NOT broad native-contact (`Fnat`) recovery (`DiffVJP_H1 − NoMap` has negative mean `ΔFnat = -0.015409`). Against `PostHoc_H1`, `DiffVJP_H1` wins `Q` on only `8/20` pairs (and `-0.001079` on `8UAU` fixed Top-1), while winning `Fnat` on `16/20` pairs; therefore replace unqualified "outperformed" with **"conditional continuous-score gain (primarily LRMSD-driven) on two same-family (`tRNA`) whole-complex independent targets relative to `J_intact` and phase-scrambled `G-null`"**.

## Erratum 3: Table 4.1 Single-Entry Correction & Rounding / Denominator Disambiguation
- **Table 4.1 (`8Z1F_nhmmer`)**: Row `DiffVJP_Gnull_Intact_raw`, column `Top-1 Fnat u / v` printed `0.235 / 0.235`. The exact `v` value is **`0.265`** (`9/34 = 0.264706`); only post-relaxation `DiffVJP_Gnull_Intact [v]` is `0.235` (`8/34 = 0.235294`). (This was the sole entry among 630 numbers in Section 4 exceeding 1-ULP rounding.)
- **1-ULP rounding disclosure**: Pre-locked hierarchical rounding in `card2a_eval_report.json` (`+0.019262`, `+0.020529`) vs direct unrounded sample-difference averaging (`+0.019261`, `+0.020530`) differs by `1e-6` (both reported transparently).
- **Fixed Top-1 vs 10-sample `H2` denominators in §1 prose**: In §1, `PostHoc_H1 − NoMap` `H2` deltas cited for `8Z1F` (`+0.041209`) and `8UAU` (`+0.024687`) and `9GBZ_cmsearch Diff − Gnull` (`+0.024993`) are **10-sample `8 Å` means**; the corresponding **fixed Top-1 `8 Å` means** are `+0.036255`, `+0.020950`, and `+0.021260`.

## Erratum 4: `PostHoc` Deadzone Floor Saturation & Separate Displacement Ratios
- **`PostHoc_Gnull` deadzone saturation**: `PostHoc_Gnull_Local` hit the gradient normalization/deadzone floor on **`9,600 / 9,600` optimization steps** (`3,200 / 3,200` on Tier-1), compared to **`0 / 9,600` (`0 / 3,200` on Tier-1)** for `PostHoc_H1_Local` and `0 / 9,600` for `PostHoc_NoEM_Local`. Hitting the floor does not imply zero gradient; rather, `PostHoc_Gnull` is NOT perturbation-matched to `PostHoc_H1`.
- **Separate displacement ratios (do not pool `NoEM` and `G-null`)**:
  - Set-mean `Gnull / H1` realized total RMS move ratio: **`2.033–7.353`** across all 12 sets (Tier-1: `2.033–3.080`).
  - Set-mean `NoEM / H1` realized total RMS move ratio: **`1.580–6.352`** across all 12 sets (Tier-1: `1.580–2.150`).
  - Explicit global rigid rotation `>= 9.99°` (out of 60 samples): `G-null 60/60`, `NoEM 51/60`, `H1 5/60`. Because `NoEM`'s internal distance regularizer does not constrain global rigid-body motion, total RMS displacement cannot be treated as pure internal deformation.
  - `PostHoc_H1` elastic RMS: `0.0446–0.0782 Å` (set-mean), `0.041–0.116 Å` (per-sample).

## Erratum 5: Geometry Scope, Withdrawal of "Spotless", and Full 660-Candidate Denominators
- **Withdraw "spotless" for the 36 `PostHoc` fixed Top-1s**: While `new_same_nonlocal_<1.5 Å` was `0/36`, `8CBO PostHoc_NoEM_Local [v]` and `PostHoc_Gnull_Local [v]` each retained **`1` pre-existing same-type non-local `<1.5 Å` overlap** (`same_nonlocal_lt15_total = 1, new = 0`).
- **36 relaxed diffusion fixed Top-1s**: Total same-type non-local `<1.5 Å` pairs dropped `131 → 14` (`new` relative to `Base_raw`: `122 → 7`).
- **Exact geometry evaluation scope**: Full bond/chirality/piercing geometry was evaluated on **`178 / 660`** predictions (the union of fixed and native Top-1s; `132` fixed Top-1s had `0` breaks, `0` checked chirality flips, `0` checked ring piercings — do not extrapolate to the unchecked `482` candidates).
- **Full 660-candidate atomic-pair counts (independently computed by Codex #2 across all 660 structures)**:
  - `60` `NoMap` candidates: severe PR `<1.5 Å` pairs `369 → 6`, new same-type `<1.5 Å` pairs `1`.
  - `180` `PostHoc` candidates: severe PR `<1.5 Å` pairs **`42`** (pair count, not failed-target count).
  - `180` diffusion candidates: severe PR `<1.5 Å` pairs `1,224 → 15`, new same-type `<1.5 Å` pairs vs `Base_raw` `818 → 95`.
- **VRAM reporting precision**: Per-entry maximum reserved VRAM spans `16.846–37.814 GiB`; per-stage logged peaks span `14.781–37.814 GiB`.

## Erratum 6: Tightened Causal & Reference-Coverage Wording
- **`J_intact` vs `NoMap` difference is NOT solely global map-frame drift**: On the 4 Tier-1 fixed Top-1s, unaligned full-atom RMSD between `J_intact` and `NoMap` is `6.386–9.865 Å`, and after optimal global `det=+1` rigid superposition **still remains `3.175–5.193 Å`** (both global pose offset and internal conformational divergence coexist; their separate causal shares of `ΔH2` are not isolated).
- **`9GBZ_cmsearch` `85.5%` wording**: `0.018874 / 0.022076 = 85.5%` is a realized mean-difference decomposition ratio between `J_intact − NoMap` and `DiffVJP_H1 − NoMap`, **not** a variance estimate.
- **Reference coverage & non-overclaiming**: Modeled vs reference residue matching is partial on `8Z1F` (RNA `66/86`, protein `668/826`), `8UAU` (main protein `332/519`, peptide `12/12`, RNA `76/76`), and `9GBZ` (long RNA `79/135`). Handedness margin (`orig` vs `mirrored_x`) does not prove absolute hand correctness or full-chain fold quality; `8CBO`'s shared corner correlation does not uniquely identify the deposition masking procedure.
- **Mechanistic boundaries**: Remove unsupported causal phrasing ("stays on the learned diffusion manifold", universal ceiling of local EM inferred from two low-start cases, or focused-map volume as proven cause of `9GBZ_cmsearch` attenuation). Card #2A establishes strictly: (1) zero net rescue on the two low-start development entries under this configuration, (2) conditional `LRMSD`-driven continuous DockQ gain for `DiffVJP_H1` vs `J_intact`/`G-null` on two same-family `tRNA` independent half-map targets (`0/2` strict dual-set pass gain), (3) `20/20` `Fnat` loss despite `20/20` `H2`/`LRMSD` gain for `PostHoc_H1` vs `NoMap`, and (4) preserved dual-set `v1/v2` fidelity on `8VZ6`.
