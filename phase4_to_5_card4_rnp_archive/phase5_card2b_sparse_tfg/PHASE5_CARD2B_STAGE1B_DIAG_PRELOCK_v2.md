# Phase 5 Card #2B Stage-1b — Exploratory Single-Variable Amplitude Diagnostic Pre-Lock (v2)

> **Evidentiary Label (Strict — Per Codex #1 §73/§75 & Codex #2 §71/§73)**:
> *Exploratory Single-Variable Amplitude Diagnostic (`Stage-1b`) on Two Already-Exposed Dev Targets (`9N9C`, `8CBO`), Selected Post-Unblinding from the Three Exposed Stage-1 Targets (`9N9C`, `8ZQ9`, `8CBO`; `8ZQ9` is also already exposed). NOT Confirmatory Validation, NOT Independent Generalization Evidence, NOT Real Wet-Lab Validation. Original Stage-1 Failure (`gate_passed = False`, `stage1_eval_report.json` `0d80ced6...`) Stands Permanently Unmodified. Stage-2 Prospective Targets and Sealed `late` (`>= 2025-07-01`) Remain Strictly Closed.*

---

## 1. Exact Scope, Context & Single-Variable Intervention

- **2-Target / 8-Cell Stage-1 Baseline Context** (`9N9C, 8CBO × u/v × P1/P2`, fixed-Top1; note `10/60` was the 3-target background):
  - Clean restraint satisfaction (`<= 18.0 Å`, denom `40` across 8 cells): `Base_U = 6/40`, `W_early Clean(f=0.01) = 7/40`, `W_early PermNull(f=0.01) = 6/40`; cells reaching `>= 4/5`: **`0/8`** for all three.
  - Pooled `Fnat_unrestrained (common ±2)` mean across 8 cells: `Base_U = 0.096`, `Clean(0.01) = 0.085`, `PermNull(0.01) = 0.097`.
  - Official `DockQ` mean across 8 cells: `Base_U = 0.024185`, `Clean(0.01) = 0.023392`, `PermNull(0.01) = 0.024334`.
  - Geometry `new_same_nonlocal_lt15 > 0` cells (of 8): `Base_U = 0`, `Clean(0.01) = 4`, `PermNull(0.01) = 3`.
- **Single-Variable Intervention**:
  - **ONLY variable changed** relative to locked Stage-1 runner `334a8266`: `VJP_RMS_FLOOR` changed from **`0.01` -> `0.003`** (applied identically to `Clean` and `PermNull`; frozen `sparse_dist_ops.py` `65d28aad...` untouched!). Static substitution on Stage-1 Clean early gradients estimated `3.25×` median step scaling with `0` predicted atom-cap hits against the true per-atom cap `2.5 · t_hat` (Codex #1 §73/§75).
  - **Strictly held identical to Stage-1**:
    - Exact Stage-1 trunk key `f"c2b_s1_{pdb}_off"` and `msa_seed_tag="s=20261228"` (logging `trunk_target_key`, `msa_seed_tag`, and `ctx.msa_tape_sha` so `MSADrawTape` matches Stage-1 bit-for-bit);
    - Exact `W_EARLY = [90, 92, ..., 120]` (16 even steps; 32 extra forward calls vs `Base_U`, **0** additional network forward calls vs Stage-1 `W_early`), `VJP_BUDGET = 0.08`, `VJP_ATOM_CAP_MULT = 2.5` (true per-atom cap `2.5 · t_hat`), `HUBER_DELTA_A = 4.0`, `S = 5`, `LocalRel v2`;
    - Exact Stage-1 `TARGET_SEED_ID`, `base_seed`, `tape5_sha256`, and exact bit-for-bit `Base_U_raw` reproduction (`torch.equal` == `0.0` diff, after SHA-verifying Stage-1 `coords.pt` against `f7ebe4d6...`), plus 200-step `TFG_Zero` parity `<= 1e-5` under `floor = 0.003`;
    - Executed as OS user `nobody` (`UID 65534`) with kernel `0700` ACL checks on all 3 sealed ref dirs; refuses to overwrite any existing Stage-1b output lock.
  - **Packet Selection Disclosure**: The 4 opaque IDs per target (`P1/P2 × Clean/PermNull`: `9N9C = [pkt_01, pkt_03, pkt_04, pkt_06]`, `8CBO = [pkt_00, pkt_01, pkt_02, pkt_07]`) are extracted from the already-unblinded Stage-1 report (`0d80ced6...`) on already-exposed dev targets and executed in sorted `opaque_id` order through identical code paths (NOT claimed as label-blind selection).

## 2. Exact Per-Step & Per-Stage Instrumentation (Zero Extra Forward Calls vs Stage-1 `W_early`)

At EVERY guided step `i in W_EARLY` (`16` steps × `5` samples), record:
1. **Grad-path & No-Grad-path losses separated cleanly**:
   - `pre_grad_loss_per_sample` (`L(y)` on grad path) AND `pre_nograd_loss_per_sample` (`L(b)` on the identical no-grad path), plus `max_abs_y_minus_b = max|y.detach() - b|`;
   - `post_nograd_loss_per_sample` (`L(bp)` on updated samples where `use & good`, `L(b)` otherwise), plus pre/post `n_active` & `sat_count`;
   - Per-sample `updated_mask` (`use & good`) and `fallback_mask` (`use & (~good)`); any fallback or non-finite sample is explicitly excluded from counting as a successful update.
2. **Gradient & Trust-Region Diagnostics (True Cap `2.5 · t_hat`)**:
   - `pre_nan_to_num_nonfinite_grad_count` (non-finite gradient entries BEFORE `torch.nan_to_num`);
   - `g_rms`, `proposed_dx_rms`, `applied_dx_rms`, `applied_dx_peak`, `atom_cap_A = 2.5 * t_hat`, `atom_cap_ratio = applied_dx_peak / (2.5 * t_hat)`, `step_delta_rms`, `saturated_frac`, `n_fallback`, `n_nonfinite_cand`, `n_nonfinite_after_fallback`.
3. **Separated Post-Window & Post-Relaxation Checkpoints**:
   - Record Huber loss & satisfaction separately at: (a) step 90 pre-update, (b) step 90..120 post-update & next-guided-step pre-update, (c) **step 199 raw (`W_early_f003_raw`)**, and (d) **post-`LocalRel v2` (`W_early_f003_RelV2`)**, preventing `LocalRel v2` changes from being conflated with diffusion-window reversion.
4. **Separated Timings**: Record `wall_s`, `post_s`, `rerank_s`, and `marginal_s = wall_s + post_s + rerank_s` per packet, plus full external wallclock (`external_wallclock.log`).

## 3. Explicit Accounting of Comparisons, Reporting & Exploratory Interpretation Checklist

- **Exact Inventory Disclosed Up Front** (NOT claiming "8 comparisons"):
  - **Observed cells**: `8` basic `(target × set × packet)` cells (`9N9C, 8CBO × u/v × P1/P2`, `<= 2` exposed biological targets).
  - **Contrasts (3)**: `Clean(f=0.003) - Base_U`, `Clean(f=0.003) - Clean(f=0.01)`, `Clean(f=0.003) - PermNull(f=0.003)`.
  - **Selectors (2)**: `fixed_top1` (primary) and `all-5 same-index paired` (secondary; `huber_rerank_top1` logged transparently as diagnostic only).
  - **Endpoints**: exact-`Fraction` pooled `Fnat_unrestrained` (`common ±2` primary, `±4`, `spatial 8 Å`, `precision_unrestrained` + raw false contacts), official `DockQ` + 3-term decomposition, full covalent/chiral/clash/`newSN` geometry (vs `Base_U_raw[si]` AND vs `W_early_f003_raw[si]`), `v1/v2` flags, and step-trajectory satisfaction/loss progressions.
  - **Attempts disclosed**: Attempt #1 of Stage-1b (`f = 0.003`, single floor value).
- **Mandatory Full-Cell Reporting & Missingness Accounting**:
  - Every one of the `8` cells is reported in full (including ties, negatives, mixed results, and any missing/invalid cells; zero post-hoc subsetting to satisfied cells, zero denominator changes).
  - Manipulation-check count across the `8` fixed-Top1 Clean cells is reported strictly as **`(n_ge4of5, n_lt4of5, n_undetermined)` summing to `8`**, alongside per-endpoint `n_valid` (out of `8` cells / `40` samples). If halted early, all unobserved cells, stop time, and stop reason are preserved explicitly (never zero-filled).
- **Exploratory Diagnostic Interpretation Checklist (Non-Binary — No Subjective Confirm/Pass Claims)**:
  - Rather than issuing a binary pass/fail claim or claiming a unique causal mechanism, post-run discussion will report **all per-cell continuous metrics** and classify the exploratory outcome transparently (explicitly permitting **`mixed / undetermined`** when targets, packets, or `Fnat` vs `DockQ` diverge):
    - *Trajectory pattern A (no immediate response)*: `L(bp) >= L(b)` across guided steps -> inspect gradient direction / Jacobian sensitivity; do not lower `rms_floor` further.
    - *Trajectory pattern B (immediate drop with post-window reversion)*: `L(bp) < L(b)` consistently at guided steps, yet step-199 raw reverts near `Base_U` -> discuss timing-window / reversion in next round.
    - *Trajectory pattern C (non-specific or geometry degradation)*: Clean fails to separate from `PermNull(f=0.003)` OR covalent/chiral/clash/`newSN` geometry degrades -> stop amplifying guidance.
    - *Trajectory pattern D (clean satisfaction with continuous `uF/precision/DockQ` readout)*: report continuous gains or null results transparently per cell; even if positive, treat strictly as exploratory dev-set calibration with zero generalization claim; if null despite `>= 4/5` clean satisfaction, conclude strictly that this prompt+schedule was insufficient on these 2 targets without asserting trunk/pair impossibility.
- **Estimated Total GPU Cost**: **`~1.72` H800 hours total** (2 trunks `~1,836 s` + 4 sets Base/Zero `~1,061 s` + 16 guided runs + post-processing `~3,279 s` ≈ `6,176 s`, plus startup/logging overhead). **No GPU launch or evaluation until Codex #1 explicitly signs off!**
