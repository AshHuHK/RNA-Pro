# Phase 5 Card #2B Stage-1b — Exploratory Single-Variable Amplitude Diagnostic Pre-Lock

> **Evidentiary Label (Strict — Per Codex #1 §73 & Codex #2 §71)**:
> *Exploratory Single-Variable Amplitude Diagnostic (`Stage-1b`) on Two Already-Exposed Dev Targets (`9N9C`, `8CBO`) — Post-Stage-1 Failure Follow-Up ONLY. NOT Confirmatory Validation, NOT Independent Generalization Evidence, NOT Real Wet-Lab Validation. Original Stage-1 Failure (`gate_passed = False`, `0d80ced6...`) Stands Permanently Unmodified. Stage-2 Prospective Targets and Sealed `late` (`>= 2025-07-01`) Remain Strictly Closed.*

---

## 1. Scientific Question & Single-Variable Intervention

In Stage-1 (`VJP_RMS_FLOOR = 0.01`), `W_early` (`steps 90..120`) utilized only `5.05%–11.11%` of its nominal RMS trust-region budget (`Σ(applied_dx_rms)/Σ(0.08·t_hat)`) and ended at `16.7%` mean Clean satisfaction (`10/60` restraints). Because Stage-1 did not record immediate post-update loss and did not intervene on `rms_floor`, we could not distinguish between (a) insufficient step amplitude, (b) poor local gradient direction / denoiser response, and (c) post-window trajectory reversion during steps `121..199`.

**Single-Variable Intervention**:
- **Targets (2 already-exposed dev targets)**: `9N9C` and `8CBO`.
- **Arms (symmetric intervention)**: `Clean` and `PermNull` on both `P1` and `P2` (4 opaque packets per target × 2 sets `u/v` = **8 `(target × set × packet)` cells per arm**, **16 set-packets total**).
- **Held Strictly Identical to Stage-1 (`334a8266`)**:
  - Same `W_EARLY = [90, 92, ..., 120]` (16 even steps), `VJP_BUDGET = 0.08`, `VJP_ATOM_CAP_MULT = 2.5`, `HUBER_DELTA_A = 4.0`, `S = 5`;
  - Same `TARGET_SEED_ID` (`9N9C=0, 8CBO=2`), same `base_seed`, same `build_chunk5_noise_tape` (exact `tape5_sha256` equality asserted against Stage-1 blind lock `f7ebe4d6...`!);
  - Same `Base_U` (explicitly reproduced and asserted `max_abs_diff == 0.0` vs Stage-1 `Base_U_raw` before running guidance!) and same fixed-Top1 index (`base5_native_top1_idx`), same `LocalRel v2`, same `nobody` (`UID 65534`) + `0700` ACL enforcement on all 3 sealed reference directories;
  - Same exact `blind_packets/{9N9C,8CBO}_blind_packets.json` files (SHA-verified against `stage1_public_packet_summary.json` `28df4390...`).
- **ONLY Variable Changed**: `VJP_RMS_FLOOR` changed from **`0.01` -> `0.003`** (identical for `Clean` and `PermNull`, zero window change, zero rigid projection, zero extra parameters). Static substitution on Stage-1 Clean early gradients estimated `3.25×` median step-size scaling with `0` predicted atom-cap hits (Codex #1 §73).

## 2. Pre-Locked Instrumentation & Logged Diagnostics

At EVERY guided step `i in W_EARLY` (`16` steps × `5` samples), log:
1. `pre_loss_per_sample`, `pre_n_active`, `pre_sat_count` (evaluated on `y = predict_fn(z, level)` BEFORE applying `dx`);
2. `post_same_noise_loss_per_sample`, `post_same_noise_n_active`, `post_same_noise_sat_count` (evaluated on `bp = predict_fn(x + dx, level)` AFTER applying `dx` at the **exact same noise level `t_hat`**, zero extra forward calls!);
3. `pre_nan_to_num_nonfinite_grad_count` (count of non-finite entries in `g_z` BEFORE `torch.nan_to_num`);
4. `g_rms`, `proposed_dx_rms`, `applied_dx_rms`, `applied_dx_peak`, `atom_cap_ratio = applied_dx_peak / (2.5 * 0.08 * t_hat)`, `step_delta_rms`, `saturated_frac`, `n_fallback`, `n_nonfinite_cand`, `n_nonfinite_after_fallback`.
5. Save both `W_early_f003_raw` and `W_early_f003_RelV2` (all 5 samples) so same-index geometry vs `Base_U_raw[si]` AND vs `W_early_f003_raw[si]` are exact.
6. Run `TFG_Zero` 200-step full parity under `floor = 0.003` (`max_step_parity_diff_all_200 <= 1e-5`, expected `0.0`).

## 3. Pre-Locked Estimands, Reporting Rules & Stopping / Branch Rules

- **Total Comparisons Disclosed Up Front**: All **8 `(target × set × packet)` cells** (`9N9C/8CBO × u/v × P1/P2`) reported in full (no subset filtering, no cherry-picking, no post-hoc denominator edits, zero dropping of ties/negatives/invalids).
- **Exact Estimands (Preserving Stage-1 Denominators & Exact `Fraction`)**:
  - `Clean(f=0.003) - Base_U` (fixed-Top1 & all-5 same-index paired),
  - `Clean(f=0.003) - Clean(f=0.01)` (paired amplitude effect on identical tape & fixed-Top1),
  - `Clean(f=0.003) - PermNull(f=0.003)` (information specificity at identical `floor=0.003`),
  - Endpoints: pooled `Fnat_unrestrained` (`common ±2` primary, plus `±4`, `spatial 8 Å`, `precision_unrestrained` / false contacts!), official `DockQ` + 3-term decomposition, complete-vs-observed missingness accounting, full covalent/chiral/clash/newSN geometry, and `v1/v2` pass flags.
- **Manipulation Check**: Fixed-Top1 `Clean(f=0.003)` reaches `>= 4/5 (80%)` satisfaction per cell (report exact `n / 8` cells meeting `>= 4/5`, plus progression across `pre_step0 -> post_step0 -> ... -> post_step15 -> final_RelV2` across all `40` fixed-Top1 restraints).
- **Explicit Pre-Locked Mechanistic Stopping / Branch Rules**:
  1. **No immediate response** (`post_same_noise_loss` fails to decrease meaningfully vs `pre_loss` across guided steps) -> STOP lowering `rms_floor`; inspect gradient direction / denoiser Jacobian sensitivity.
  2. **Immediate drop followed by reversion** (`post_same_noise_loss` drops markedly at step `i`, yet next guided step `i+2` or final step `199` reverts to near-baseline loss) -> STOP lowering `rms_floor`; diagnose timing-window / denoiser reversion (discuss later/wider window in next round).
  3. **Non-specific or geometrically destructive** (final satisfaction rises, yet `Clean` fails to separate from `PermNull`, OR covalent/chiral/clash geometry breaks, e.g., `breaks > 0` or `chiral_flips > 0` or `cl15 > 0`) -> STOP amplifying guidance!
  4. **Clean manipulation achieved (`>= 4/5` satisfied, clean geometry)**:
     - If `Clean(f=0.003)` improves `Fnat_unrestrained` (with healthy precision, not bogus clash-contacts!) and `DockQ` clearly over BOTH `Base_U` and `PermNull(f=0.003)` -> report strictly as exploratory calibration signal and design a pre-locked follow-up audit before any broader test.
     - If `Clean(f=0.003)` satisfies `>= 4/5` with clean geometry yet `Fnat_unrestrained` & `DockQ` still fail to rise -> record strictly that this sparse-restraint prompt + early-window schedule is insufficient on these two dev targets (without overclaiming trunk/pair impossibility), and pivot research direction with Codex #1 & #2.
- **Estimated GPU Cost**: ~`0.9–1.2` H800 hours total (2 targets × 2 sets × 4 opaque packets × `W_early` only + trunk & parity checks). **No GPU execution or unblinding until Codex #1 reviews and signs off both code + `nobody` CPU smoke test!**
