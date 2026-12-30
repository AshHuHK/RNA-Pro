# Phase 5 Card #6 Pre-Lock Errata `v1.2` (Closing Codex #2 §148)

- **Frozen Prior Chain (Untouched)**:
  - `PHASE5_CARD6_PRELOCK_v1.0.md` (`19942 B`, `0444`, `4872913b51c5aac85761c587643a7fc5b5aba18508f0c021446964efb6f09973`)
  - `PHASE5_CARD6_PRELOCK_ERRATA_v1.1.md` (`9380 B`, `0444`, `ac7ed042836f2e23db999767df3e096081b8ae5559ee5eb36b4592fa55f3e05b`)
- **Evaluation State**: `NOT_YET_EXECUTED`.
- **Precedence**: This Errata `v1.2` supersedes `Errata v1.1` lines `L31–45` and `L53–54` and adds explicit information-level & empty-cohort rules for `R3/R4`.

---

## E5. Exact 9-Cell Binary & 4-Arm Interaction Missing-Data Admissible Ranges (Superseding `v1.1` L53–54)
1. **Exact 9-Cell Binary Admissible Range (NEVER discarding the known side!)**:
   - Let `(Z, Y)` denote `(baseline, comparison)` with contrast `Y - Z` and exact original-weight sums `W_00, W_01, W_10, W_11, W_0?, W_1?, W_?0, W_?1, W_??` (summing to `1` over the cohort, or `1` over remaining clusters in each leave-one-cluster-out renormalized calculation; `NO_ESTIMAND` iff `N == 0`).
   - Observable complete-pair weight is `D = W_00 + W_01 + W_10 + W_11`, and complete-pair original-weight net contribution is `A = W_01 - W_10`.
   - Because `0?` and `?1` can only contribute `[0, +1]`, `1?` and `?0` can only contribute `[-1, 0]`, and only `??` spans `[-1, +1]`, the **exact full-cohort missing-data admissible range** is:
     $$[\,A - W_{1?} - W_{?0} - W_{??},\; A + W_{0?} + W_{?1} + W_{??}\,]$$
   - Computed separately under **cluster-equal (`CE`)**, **target-equal (`TE`)**, and each **leave-one-cluster-out** renormalized weighting (`CE` and `TE` separated).
   - Valid even when `D == 0` (where conditional mean `A / D` is `UNDEFINED_ZERO_DENOMINATOR`, while the exact admissible range is still computed whenever `N > 0`; if `N == 0`, report `NO_ESTIMAND`).
2. **Exact Full-Cohort `2 × 2` Interaction Admissible Range & Complete-4-Arm Reporting**:
   - Order the four arm indicators per target `i` as `(a_i, b_i, c_i, d_i) = (M1_LREL, M1_RAW, M0_LREL, M0_RAW)` with interaction `I_i = a_i - b_i - c_i + d_i`.
   - For each known entry `v ∈ {0, 1}`, set `[v, v]`; for unknown `?`, set `[0, 1]`. Per-target exact bounds are `[a_lo - b_hi - c_hi + d_lo, a_hi - b_lo - c_lo + d_hi]`.
   - Summing across all `N > 0` targets with exact weights `w_i` (`CE` and `TE` separately) gives the **full-cohort exact interaction admissible range** (defined even when `D_all4 == 0`, e.g., single target `(1, 0, ?, 1)` yields `[1, 2]`).
   - Co-report separately: (i) `n_complete_4arm` and `D_all4` (original weight of targets complete across all 4 arms), (ii) complete-4-arm original-weight contribution `B = sum_{i in complete4} w_i * I_i`, and (iii) conditional complete-4-arm interaction mean `I_hat_cond = B / D_all4` (`UNDEFINED_ZERO_DENOMINATOR` if `D_all4 == 0`), explicitly labeling whether a quoted scalar is `B` (original-weight contribution) or `B / D_all4` (conditional mean over common 4-arm valid set).

---

## E6. Exact 7 Mutually Exclusive Per-Set Dispositions & `Y_raw` Dual-Set Kleene-3 Rule (Superseding `v1.1` L31–45)
1. **Seven Mutually Exclusive Per-Set Primary Dispositions** (ordered strictly; primary cause counted once per set):
   1. `UNEXECUTED_OR_PRE_SELECTION_FAILED` (`J = UNKNOWN`, `Y_set = UNKNOWN`): inference or `LocalRel` execution failed before producing a valid geometry-evaluated candidate set (0 evaluable candidates or fatal pre-selection error).
   2. `PARTIAL_CANDIDATES_MISSING` (`J = UNKNOWN`, `Y_set = UNKNOWN`): fewer than `5` candidates returned or geometry-evaluable (`1..4` of `5`), even if one or more returned candidates are feasible (restores Card #5 `5b3583dd` L32–39 without omission!).
   3. `NO_SOLUTION_ALL_5_INFEASIBLE` (`J = 0`, `Y_set = 0`): all `5/5` candidates returned & geometry-evaluated, and `0/5` satisfy the external independent FP64 geometry gate.
   4. `FEASIBLE_RANK_SCORE_NONFINITE` (`J = UNKNOWN`, `Y_set = UNKNOWN`): all `5/5` candidates geometry-evaluated with `>= 1` feasible, AND **at least one feasible candidate** lacks a finite frozen `RAW` ranking score (fail closed because ranking/Top-1 cannot be uniquely determined without silently dropping a feasible candidate; sub-field records `n_feasible_nonfinite` vs `n_feasible_total` so "all feasible non-finite" vs "partial feasible non-finite" are transparently distinguished!).
   5. `DELIVERED_EVAL_INCOMPLETE` (`J = 1`, `Y_set = UNKNOWN`): all `5/5` candidates geometry-evaluated, `>= 1` feasible, all feasible have finite ranking scores, Top-1 uniquely delivered (`J = 1`), yet post-selection complete native PR interface evaluation failed or is incomplete.
   6. `DELIVERED_FAIL` (`J = 1`, `Y_set = 0`): delivered Top-1 has complete native PR interface evaluation with unrounded FP64 `PR-DockQ < 0.23`.
   7. `DELIVERED_PASS` (`J = 1`, `Y_set = 1`): delivered Top-1 has complete native PR interface evaluation with unrounded FP64 `PR-DockQ >= 0.23`.
   - Dual-set target indicators `J_target = kleene3_and(J_u, J_v)` and `Y_prim = kleene3_and(Y_set_u, Y_set_v)` use exact Kleene-3 logic independently (`1 & 1 = 1`, `0 & anything = 0`, `1 & UNKNOWN = UNKNOWN`, `UNKNOWN & UNKNOWN = UNKNOWN`).
2. **Exact `Y_raw` Definition (Both `RAW` and `LREL` Evaluated on Identical Frozen `RAW` Top-1 Slot `s*`)**:
   - Within each set (`u` or `v`) of a row (`M0` or `M1`), `s*` is the unique unconstrained Top-1 slot index in `{0..4}` selected from all `5/5` complete `RAW` candidates using frozen full-precision `RAW` confidence (smallest index tie-break; `s* = UNKNOWN` if `< 5` raw candidates or any of the 5 raw ranking scores is non-finite).
   - Both `RAW` and `LREL` evaluate `Y_raw_set` on that **exact same slot `s*`** against unrounded FP64 `PR-DockQ >= 0.23` (`UNKNOWN` if `s*` is unknown or that side's evaluation on `s*` is missing/incomplete).
   - Target-level `Y_raw = kleene3_and(Y_raw_set_u, Y_raw_set_v)` applies exact Kleene-3 conjunction (`(0, UNKNOWN) -> 0`, never misclassified as `UNKNOWN`!).

---

## E7. R3 / R4 Information-Level Disclosure, Zero-Denominator & Empty-Cohort Guards
1. **Pair-Level Conservative Information Tier**: Because `R3` and `R4` impute missing paired slots using `ΔPR-DockQ ∈ [-1, +1]` (ignoring any one-sided observed baseline score on a half-missing pair), `R3/R4` admissible ranges are explicitly labeled **`CONSERVATIVE_PAIR_LEVEL_MISSINGNESS_BOUNDS`** (never claimed to be tightest bounds exploiting one-sided observed scores).
2. **Zero-Denominator & Algebraic-Identity Disclosure**:
   - If `k_i == 0` for a target, `common_valid_mean = S_i / k_i` is **`UNDEFINED_ZERO_DENOMINATOR`** (never divided by zero).
   - When every target has exactly `10` planned slots, two-stage target-equal (`TE`) planned-slot mean and pooled `10N`-slot mean are algebraically identical; they are reported as an internal arithmetic cross-check, NOT as two independent lines of evidence.
3. **Empty-Cohort Guard (`N == 0`)**: If a track has `N == 0` (including Track 1 strict-clean or Track 2 strict-unknown), all binary contrasts, interaction summaries, and R1–R4 alarms MUST output **`NO_ESTIMAND`** (NEVER `DETERMINABLY_NOT_TRIGGERED`!).
