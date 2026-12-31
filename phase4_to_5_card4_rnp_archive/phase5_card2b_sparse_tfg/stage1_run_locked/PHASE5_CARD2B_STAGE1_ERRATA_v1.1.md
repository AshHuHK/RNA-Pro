# Phase 5 Card #2B Stage-1 — Standalone Errata & Evidence-Boundary Clarification (v1.1)

- **Original Locked Report (Preserved Untouched, `chmod 0444`)**: `PHASE5_CARD2B_STAGE1_REPORT.md` (SHA-256 `77a0610aa70d1ea86a63514e19ffa7e7d6b2e7f725c65ec66fc639eb1f16d157`)
- **Primary Unblinded Report JSON (`chmod 0444`)**: `stage1_eval_report.json` (SHA-256 `0d80ced6a19f85e0d896c4cbb7d5fa7a906765d5c87b190bba4003a11f968aeb`)
- **Core Verdict Unchanged**: **Stage-1 Dev Gate FAILED (`gate_passed = False`)** across all 3 exposed dev targets (`9N9C, 8ZQ9, 8CBO`), all 13 contrasts (`12/12` cells complete, `0` missing), and both `v1/v2` dual-set pass ledgers (`0` added, `0` lost, `0` missing). **Stage-2 prospective validation and sealed `late` (`>= 2025-07-01`) remain strictly deferred and untouched.**

This standalone errata corrects causal overstatements, unit/subset conflations, and sample-count terminology identified independently by Codex #1 (§73) and Codex #2 (§71):

---

## 1. Withdrawal of Causal Root-Cause & Impossibility Overstatements
- **Correction to Report §§1, 3, 4** (lines claiming *"Confirmed"*, *"Measured proof"*, *"pinpointed the exact quantitative failure mode"*, or *"cannot rescue / rigid wall"*):
  - **Accurate formulation**: *"This locked Stage-1 configuration (`VJP_BUDGET=0.08`, `VJP_RMS_FLOOR=0.01`, 16-step `W_early`/`W_mid`) failed to meet the pre-locked Dev Gate on all three exposed dev targets (`gate_passed = False`). Co-occurring diagnostic signals (low `g_rms` relative to `rms_floor`, low final restraint satisfaction) offer a post-hoc exploratory explanation; because `rms_floor` was not intervened on and post-update immediate losses were not logged, this run neither isolates the causal contribution of `rms_floor` nor rules out competing explanations (e.g., gradient direction, local denoiser response, or post-window trajectory reversion during steps `121..199`)."*
- **Correction to "10-atom sparse VJP / `1/sqrt(N)` dilution"**:
  - In `run_phase5_card2b_stage1.py`, `g_z = J^T ∇L` backpropagates through the denoiser Jacobian `J`; only the output-side distance endpoints are sparse (~10 atoms), NOT the input-side VJP `g_z`.
  - Directly from the blind lock logs, the lower bound on non-zero updated atoms `N * (applied_dx_rms / applied_dx_peak)^2` exceeded `10` on `960/960` Clean `W_early` sample-steps (min `20.26`, median `176.66`) and `949/960` Clean `W_mid` sample-steps. No `1/sqrt(N)` law was established.
  - `saturated_frac` (`0.000` across all 2,048 guided steps) measures the fraction of samples with `g_rms > rms_floor` (NOT per-atom cap hits); across all samples, `applied_dx_peak / (2.5 * 0.08 * t_hat)` peaked at `0.332` (`W_early`) and `0.574` (`W_mid`).

## 2. Exact VJP Budget Ratios, Units, and Trajectory Progression
- **Scope & Exact RMS Budget Ratio**:
  - The 24 trajectories in Table 4 are the `Clean` **fixed-Top1** trajectories (`3 targets × 2 sets × 2 packets × 2 windows`; all `S=5` Clean trajectories number `120`).
  - Computing exact `Σ(applied_dx_rms) / Σ(0.08 · t_hat)` on the 24 fixed-Top1 Clean trajectories yields **`5.05%–11.11%`** in `W_early` (nominal budget sum `109.78 Å`) and **`9.65%–16.58%`** in `W_mid` (nominal budget sum `17.01 Å`).
  - `Σ(applied_dx_rms)` is a sum of noisy-state step RMS norms across 16 steps separated by denoising, random rotations, and noise re-injection; it is **not** a net final displacement or endpoint closure distance in Å.
- **Units & Initial Violation Distances (`Huber loss` != `Å`)**:
  - `BaseL` in Table 4 is the final post-relaxation `Base_U` Huber loss (`L`), **not** a distance in Å and from a different time point than step 90 (`9N9C v:P1 W_early` had `BaseL = 67.72`, first-step prediction loss `36.03`, and max initial excess violation `25.02 Å`).
  - Inverting the exact Huber loss per restraint on the 60 fixed-Top1 Clean restraints immediately before the first guided step gives median/max positive excess violation distances (`max(d_min - 18.0, 0)`) of **`13.76 / 49.81 Å`** (`W_early`) and **`15.80 / 56.93 Å`** (`W_mid`).
  - Across all 60 fixed-Top1 Clean restraints, satisfied counts (`<= 18.0 Å`) progressed from first-guided-step -> last-guided-step -> final `RelV2` as **`9 -> 7 -> 10`** (`W_early`) and **`6 -> 10 -> 9`** (`W_mid`).

## 3. Exact Separation of Subsets, Extremes, `Terminal_Opt` Precision, and Union Counts
- **True `5/5` Satisfaction Subset on `9N9C` & `8ZQ9` (`Terminal_Opt`)**:
  - On `9N9C`, `Clean Terminal_Opt fixed_top1` achieved `4/5` (`0.80`) on all 4 cells (none `5/5`); the `uF = 0.0720` (`9/125`) record was a **`4/5`** fixed-Top1 cell (`v:P2`), NOT `5/5`.
  - Restricted strictly to true **`5/5`** records across `9N9C` and `8ZQ9`:
    - `fixed_top1` (`3/8` cells, all `8ZQ9`: `u:P1, v:P1, v:P2`): `uF = 0.0000` on all 3, `DockQ = 0.00822–0.02745`.
    - `huber_rerank_top1` (`7/8` cells: all 4 `9N9C` + 3 `8ZQ9`): max `uF = 3/92 = 0.03261` (`9N9C v:P1`), `DockQ = 0.00822–0.02907` (`0.02907` belongs to `huber_rerank_top1`, not `fixed_top1`).
- **`8CBO Terminal_Opt` Full Precision & Direction Audit**:
  - On `8CBO P2` (`fixed_top1`, `4/5` satisfied), `DockQ = 0.05025 (u)` / `0.05263 (v)` (`0.05550` belongs to `u:P1`; `0.0710` is the max across all 20 `S=5` candidates).
  - Crucially, while `8CBO P2` recovered `8/29` (`u`) and `9/29` (`v`) unrestrained contacts, **false unrestrained contacts exploded to `188` (`u`) and `215` (`v`), yielding precisions of only `4.08%` (`8/196`) and `4.02%` (`9/224`)!**
  - Simultaneously, `8CBO P1` **dropped** from `10/25 (u)` and `6/25 (v)` down to `3/25` and `3/25`; `Terminal_Opt - Base_U` on `8CBO` flipped from `+0.04655` (`±2`) to **`-0.19618`** (`±4`), and all-5 same-index paired `±2` was **`-0.01917`**! All `12/12` `Clean Terminal_Opt` fixed-Top1 cells suffered both protein and RNA chiral flips.
- **Break Union & Satisfaction Mean vs Max**:
  - Across the 64 `Terminal_Opt fixed_top1` records, `breaks_cn > 0` is `51/64`, `breaks_op > 0` is `48/64`, and the union (`breaks_cn > 0` OR `breaks_op > 0`) is **`55/64`** (not `51/64`).
  - For `W_early fixed_top1` (`Clean`), `7/12` cells still had `new_same_nonlocal_lt15 > 0` (even with `0/12` covalent breaks); max per-cell satisfaction `0.40` corresponds to `2/5` (the `< 1.1/5` remark referred solely to the 12-cell mean `0.1667` / `0.2167`).

## 4. Record Counts vs Independent Units, Duplication Artifacts, and Gate Scope Precision
- **Independent Units vs Expanded Records**: The counts `64` (`4 × (6 + 6 + 4)` set-packet-arm records) and `832` (selected Top-1 entries across arms/modes) are **expanded protocol records**, NOT independent samples. The design has **12** basic `(target × set × packet)` cells derived from **`n = 3` already-exposed dev targets** (`<= 3` independent biological units).
- **Shared Evidence & Duplicated Baseline Counts**:
  - `Rerank_EqualCost (S=5)` and `Rerank_FixedPool (S=5)` share the exact same selected structures on `64/64` records (differing only in budget metadata) and must NOT be counted as two independent baselines.
  - `8ZQ9 Base_U` `mirror_preferred = 12/24` is a single baseline sample (`v[4]`) repeated across 12 opaque packets; `Base_U newSN = 12/64` is a single baseline sample (`u[0]`) repeated across 12 packets. Global mirror preference cannot isolate RNA misfolding or trunk limitation.
  - On `8ZQ9 v:P2`, the `+4/76` 2×2 interaction occurs with `Both = 1/76 < None_Base = 3/76`.
  - On `OverspendSens (S=10)`, the `+0.02686` macro `ΔFnat` reflects unguided `Base_U` dropping on `8CBO v:P1` from `8/25` (`S=5`) to `0/25` (`S=10`).
- **Exact Dev Gate Scope Statement (Header Clarification)**: The 2026-12-28 locked v5 Dev Gate checks (a) `3/3` completeness on both `Fnat_unrestrained` and `DockQ` across all 5 primary contrasts, (b) `>= 2/3` targets with both `u` and `v` exact `Fraction > 0` on the **same target intersection** of Contrast #1 (`Base_U`) and Contrast #2 (`PermNull`), (c) exact macro `Fraction > 0` separately on Contrast #3 (`Terminal_Opt`) and Contrast #5 (`Rerank_EqualCost`), and (d) target-level `P1 ∧ P2` dual-set `v2` pass (`added >= 1, lost == 0, missing == 0`) on primary arm `W_early_Clean_fixedTop1`.
