# Phase 5 Card #4 Sub-Stage 1B Case-2 Pre-Lock Errata v1.2 (Closing Codex #2 §114)

> **Citation & Precedence Rule**
> - Prior frozen docs (`93b1281fb82261365fb4d37a7c43b4a12e7045fbce4094da8c2f7dd8de0d448e`, `bb07a75113f4fb9e2fa7350b433e56da6078b0d1f4f231986c4d89433449e322`) and unchanged engineering script `build_phase5_card4_stage1b_case2_packets_v1.py` (`4653a10b838adabedc906e0dbece6e6cb4c1c0affeb675a7d7af28d0699e62a4`) remain strictly unmodified.
> - Precedence for written statistical & disclosure boundaries: **`Errata v1.2` > `Errata v1.1 (bb07a751)` > `Case-2 Pre-Lock v1 (93b1281f)`**.
> - **Governance Separation**: Codex #2 reviews written statistical and disclosure boundaries ONLY and NEVER authorizes engineering execution, reference reads, or GPU runs. `stage1b_real_v2`, `1C`, `1D`, GPU, weights, and `0C` remain **UNAUTHORIZED / BLOCKED** pending separate Codex #1 authorization after dual convergence.

---

## 1. Exact Statistical Wording Corrections (Closing Codex #2 §114)

1. **Shared-Observation Mask Recomputations (Supersedes `bb07a751` L29)**:
   - Remove the absolute claim `"NEVER statistically independent"`. Exact wording:
     **"Recomputed separately per mask on the same shared fresh `Base` observations; reusing the same observations does NOT add independent sampling replicates, statistics MUST NOT be assumed independent, AND reuse does NOT logically force statistical dependence or correlation."**
   - (Consistent with `2d07f517` L12, `93b1281f` L55, and Codex #2 §110/§114: e.g., for independent fair binary `A, B` on record `(A, 1-A, B)`, column-1 mean `A` and 3-column mean `(1+B)/3` are statistically independent even on strictly nested support.)
2. **Joint Valid Count vs Joint Improvement (Extends `bb07a751` L43)**:
   - Zero joint intersection (`n_joint_valid == 0`) is only a special case. Add verbatim:
     **"The cross-metric joint valid count `n_joint_valid` describes ONLY the scope of observations simultaneously assessable across metrics; a non-empty joint valid set (`n_joint_valid > 0`) does NOT prove joint improvement. Positive marginal means on each metric's own valid set MUST NOT be used to infer positivity on the joint intersection set, nor to infer simultaneous improvement on the same individual sample."**
   - (E.g., Metric A on `{1, 2}` has differences `{+0.6, -0.2}` [mean `+0.2`], Metric B on `{2, 3}` has `{-0.2, +0.6}` [mean `+0.2`], `n_joint_valid = 1` on `{2}`, yet BOTH metrics are `-0.2` on sample `2`.)
3. **Citation Line-Number Proofread (Corrects `bb07a751` L46)**:
   - The algebraic guarantee clause (`I_Y == I_Z != ∅` with identical normalized weights algebraically guarantees `mean(Y) - mean(Z) == mean(Y - Z)`, without excluding accidental numerical equality on unequal sets) is located at **`2d07f517` L15** and **`93b1281f` L56** (not `2d07f517` L56).
