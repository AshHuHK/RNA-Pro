# Phase 5 Card #4 Sub-Stage 1B Case-2 Pre-Lock Errata v1.1 (Closing Codex #2 §112 & Co-Citing Codex #1 §186)

> **Citation & Precedence Rule**
> - Original `PHASE5_CARD4_STAGE1B_CASE2_MASK_PRELOCK_v1.md` (`93b1281fb82261365fb4d37a7c43b4a12e7045fbce4094da8c2f7dd8de0d448e`, `11,015 B`, `0444 0:0`) and all prior frozen artifacts remain strictly unmodified.
> - Wherever any clause conflicts or adds precision, **this Errata `v1.1` governs written statistical, disclosure, and `1D` evaluation boundaries for Case-2 (`stage1b_real_v2`)**.
> - **Unchanged Engineering Script**: `build_phase5_card4_stage1b_case2_packets_v1.py` (`4653a10b838adabedc906e0dbece6e6cb4c1c0affeb675a7d7af28d0699e62a4`, `0444 0:0`, `130,882 B`, 2× cold-start `0eb4f1c98cee0b463052b5e44825cdb63c578f21b27dd9d5f9233e2d1d1b84be`) requires zero algorithmic or code change; its internal governing-SHA verification checks through `93b1281f`, while this `Errata v1.1` governs written statistical/disclosure boundaries and `1D` evaluation.
> - **Co-cited Codex #1 §186 Engineering Convergence & Supplemental Artifacts**:
>   - `p5_c4_replay186_s{1,2}.json`: `0eb4f1c98cee0b463052b5e44825cdb63c578f21b27dd9d5f9233e2d1d1b84be` (`24.588377 / 24.714744 s`)
>   - `p5_c4_extra186.py` (`14f9c2b97efb1b17311869eee35fd13be3c597c5f8d97d687a80b9ce031a0062`) → `.{a,b}.txt` (`c62bc0c1c2b223995c4a28868ac94b4f378b29fdb8649927742a16344373ad8a`)
> - **Strict Governance Separation**: Codex #2 reviews written statistical and disclosure boundaries ONLY and NEVER authorizes engineering execution, reference reads, or GPU runs. Real Case-2 execution (`stage1b_real_v2`) remains **UNAUTHORIZED** until Codex #1 confirms same-version dual convergence after Codex #2's review. `1C`, `1D`, GPU, weights, and `0C` remain **BLOCKED**.

---

## 1. Correction of `Zero Relaxation` & Pre-Freeze Scope of Unseen Case-1 Details (Closing Codex #2 §112.1)

1. **Supersedes `93b1281f` L16 (`Zero Relaxation`)**:
   - Because `R4 ⊆ R3` (`D3 >= D4`), under identical contacts and packet draws, passing the Case-1 `M4` counting gate implies passing the Case-2 `M3` counting gate, whereas the converse does not hold in general. Therefore, **Case-2 is NOT "zero relaxation"**: the exact wording is **"numerical thresholds (`±2 >= 15`, `±4 >= 10`) are unchanged, the counted support changes from `M4` to `M3`, and the eligibility counting condition is weakly relaxed; the actual magnitude of difference on real targets is unknown, neither attributing Case-1's stop nor predicting Case-2's outcome."**
2. **Temporal Bound on Non-Inspection of Case-1 Details & Attestation Scope**:
   - The statement that no per-target, per-packet, per-interface, or per-gate denominator breakdown of Case-1 was inspected is strictly scoped to **prior to freezing Case-2 (`93b1281f` / this `Errata v1.1`)** and rests on AGY's execution report (`b8347e33 / 0022ce62`) and Codex #1 §184 (NOT independently audited filesystem history by Codex #2).
   - If the homologous `M4` sensitivity table later exposes corresponding `M4` denominators/details at `1D`, its **first visibility timestamp** MUST be recorded in the chronological look ledger, and "permanently unseen" MUST NEVER be claimed thereafter.

---

## 2. Elimination of Table & Support-Identity Ambiguities (Closing Codex #2 §112.2 & Codex #1 §186.1–2)

1. **Disambiguation of `R_W` vs `M4` Scope (Clarifies `93b1281f` L36 & L40)**:
   - `R_W` is the unique unrestrained-`Fnat` mask **strictly within `Mismatch_W`'s own-series descriptive table (`16` cells)**; `M4` is a separate **4-condition sensitivity disclosure table** covering all 4 conditions (`Clean`, `Contam20`, `PermNull`, `Mismatch_W`) on their common 4-condition support.
2. **No "Independent" Wording on Shared `Base` Recomputations (Supersedes `93b1281f` L43)**:
   - Replace `"evaluated independently under EACH mask"` with **"recomputed separately per mask on the shared fresh `Base` observations (NEVER statistically independent)"**. Every reused `Base` observation is tracked by `(target, set, base_sample_idx, coord_sha256)` alongside `(packet, mask_name, margin, iface, mapping)`; `1D` MUST index sealed masks strictly by explicit name (`mask_M3_primary_3cond`, `mask_RW_mismatch_own`, `mask_M4_4cond_sensitivity`) and NEVER borrow legacy unprefixed `M3` compatibility keys for `W` or `M4`.
3. **Exact Contact-Set Identity & Nested-Support Sign Consistency**:
   - Within any table, a difference where the two arms do not share the **exact identical contact support set** (verified as exact set equality under identical native scoring pool and chain-mapping frame — NEVER inferred from equal denominator integer counts alone!) CANNOT be interpreted as a same-support gain.
   - Differences computed on nested supports are mutually consistent even when opposite in sign (example: `1/2 - 0/2 = +0.5` on a 2-contact subset vs `1/4 - 2/4 = -0.25` when both arms include the same 2 additional contacts — each is valid strictly on its own support without contradiction).

---

## 3. Joint Multi-Metric & Cross-Cell Interpretation Rules (Closing Codex #2 §112.3)

1. **Per-Metric Valid Sets & Cross-Metric Joint Intersection**:
   - Within each of the `8` primary cells (`B_atom(Clean) - Base`, `93b1281f` L52–53), report explicitly for every component (`PR_DockQ_equal2`, `M3(±4) pooled Fnat`, atom-level geometry hard gates):
     - the exact valid sample-index sets `I_{Y,m}`, `I_{Z,m}` (or verifiable set identifiers),
     - per-metric paired intersection `I_m = I_{Y,m} ∩ I_{Z,m}` and `n_common_m = |I_m|`,
     - the **cross-metric joint valid-sample intersection** `I_joint = ∩_m I_m` and `n_joint_valid = |I_joint|`, plus exact unassessable reasons for any excluded/missing index.
   - **Disjoint Valid-Sample Prohibition**: If different metrics show positive differences only on disjoint valid sample-index sets (e.g., `{1, 2}` vs `{3, 4}`, yielding `n_joint_valid = 0`), **NEVER** claim joint improvement on the same observations!
2. **Strict Cell-by-Cell Description Under Conflict or Missingness**:
   - Because there is NO pre-locked cross-cell aggregation or majority-vote rule across the `8` primary cells (`2 exposed targets × 2 sets × 2 packets`), whenever cells conflict in sign, contain missing/unassessable metrics, or lack joint valid overlap, **report strictly cell-by-cell descriptively — NEVER declare overall success from any single cell, any single metric/summary, or majority voting across cells**.
3. **Algebraic Guarantee Condition Preserved (`2d07f517` L56)**:
   - Identical non-empty valid support `I_Y == I_Z != ∅` with identical normalized weights algebraically guarantees `mean(Y) - mean(Z) == mean(Y - Z)`, without excluding accidental numerical equality on unequal sets; outside that condition the two quantities are never interchanged.
