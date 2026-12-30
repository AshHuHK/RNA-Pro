# Phase 5 Card #6 Pre-Lock Errata `v1.4` (Closing Codex #1 §262 — Unified Strict Entity Validation, Verlet-Skin Neighbor Coverage, Split 1-3 Wall & Exact Rational Alarm Accumulation)

- **Frozen Prior Chain (Untouched)**:
  - `PHASE5_CARD6_PRELOCK_v1.0.md` (`4872913b51c5aac85761c587643a7fc5b5aba18508f0c021446964efb6f09973`)
  - `PHASE5_CARD6_PRELOCK_ERRATA_v1.1.md` (`ac7ed042836f2e23db999767df3e096081b8ae5559ee5eb36b4592fa55f3e05b`)
  - `PHASE5_CARD6_PRELOCK_ERRATA_v1.2.md` (`d6adaa29c5f753389c50a464d7d009329fb49a795a9789f210601ef3c130b5eb`)
  - `PHASE5_CARD6_PRELOCK_ERRATA_v1.3.md` (`adb0213921e65f304854adc697991bccf9f4ad18aad4f7d69ba08bfaadd2b067`)
- **Evaluation State**: `NOT_YET_EXECUTED` (zero real Card #6 queries, sequences, MSAs, GPU runs, or references accessed).
- **Scope**: Aligns `E8`, `E9`, `E10`, and statistical/alarm contracts 1-to-1 with `localrel_v3_card6_v3.py` and `test_phase5_card6_gate0_contracts_and_localrel_v3.py` (closing every finding in Codex #1 §262).

---

## E12. Unified Strict Entity-Table Contract, Unknown-Sequence Equivalence & Hardened Routing (`v1.3` E8 Refinement)
1. **Clarified Presence Lower Bound (`E8 #1`)**: In `solve_ba1_copy_vector_exact_v3`, an entity's copy lower bound is set to `c_e >= 1` **only when independently proven present in BA1**; otherwise its lower bound is `c_e >= 0` (still allowing positive copy assignments `c_e >= 1` in the integer search).
2. **Single Immutable Validated Entity Table (`entity_table_sha256`)**:
   - The solver validates every entity record strictly at the single entry point: exact string `entity_id` (non-empty, zero leading/trailing whitespace, unique), exact polymer enum `type ∈ {"PROT", "RNA"}` (NO silent `.strip()` coercion; exact forbidden types `{"DNA", "HYBRID", "OTHER"}` trigger entry-level `EXCLUDED_FORBIDDEN_POLYMER_TYPE`; any other string or whitespace-padded value such as `"PROT "` raises a hard schema error), and strict positive integer `len`.
   - `evaluate_card6_ba1_eligibility_v3` consumes **ONLY** the solver's immutable validated entity table + `entity_table_sha256` + complete `copy_vector` (verifying exact key-set equality with zero dropped positive-copy entities, verifying total/protein/RNA instance sums, and computing `total_ba1_len` across the **full** copy vector rather than a filtered sublist).
3. **Fail-Closed Sequence Equivalence (`E8 #3`)**: Every positive-copy entity MUST supply either a strictly validated canonical sequence (`seq`, uppercase standard 20 AA for `PROT` or `ACGU` for `RNA` with `len(seq) == e["len"]`) or a validated 64-hex `canonical_seq_sha256` (matching if both present). If ANY positive-copy entity lacks both, eligibility returns `eligible = False, status = "ELIGIBILITY_UNKNOWN_MISSING_CANONICAL_SEQ_FOR_EQUIV_CLASS"` — **NEVER** fabricating distinct fallback keys (`UNSEQ_*`) that could undercount `prod(C_q!)`.
4. **Independent Manifest & Type-Specific Routing**: Multi-entity routing validates against an independent expected BA1 manifest `(entity_id -> type, canonical_seq, expected_copies, expected_asyms)`, enforces exact consistency across all copies of the same `entity_id`, enforces type-specific MSA status whitelists (`PROT`: `{"COLABFOLD_PROT_MSA_NONEMPTY", "RAW_ZERO_HITS"}`; `RNA`: `{"NHMMER_HITS_NONEMPTY", "RAW_ZERO_HITS"}`), checks canonical query alphabet + full SHA-256 + homolog MSA alphabet + aligned match-column width `== L`, and builds a complete reverse token-to-`(asym_id, entity_id, type, res_idx_1based)` map.

---

## E13. `LocalRel v3 v3` Stage-1 Trigger Completeness, Exact Verlet-Skin Neighbor Coverage & Universal 1-3 Hard Wall (`v1.3` E9–E10 Refinement)
1. **Production Topology Strictness (`build_canonical_topology_v3`)**: Rejects empty/whitespace-padded `chain_ids`, `res_names`, or `atom_names` and non-boolean `is_prot_atom`/`is_rna_atom`; supports explicit `expected_chain_specs` AND per-residue `expected_chain_sequences` verification in production entry.
2. **Stage-1 Full Trigger & Deterministic `O/OXT` Collapse Convention**:
   - Protein C-term re-seeding triggers if `d(C-O) > 2.20 Å`, `d(C-O) < 0.85 Å`, `d(C-OXT) > 2.20 Å`, `d(C-OXT) < 0.85 Å`, OR (when both bond lengths lie in `[0.85, 2.20] Å`) `d(O-OXT) < 1.50 Å`, under which Stage 1 deterministically re-seeds **`OXT`** anchored on `(CA, C, O)`. If both `O` and `OXT` fail bond bounds, or anchors fail `[1.0, 2.2] / [1.0, 1.6] / sin(theta) >= 0.10`, Stage 1 fails closed (`ok = False`).
   - RNA 5'-term re-seeding triggers if `d(O5'-P)` or any `d(P-OPk)` lies outside `[0.85, 2.20] Å`, OR any `d(OPa-OPb) < 1.50 Å`.
3. **Exact Verlet-Skin Neighbor-List Coverage (`0` Missed Pairs `<= 2.35 Å` Across All 320 Steps)**:
   - Let `skin_margin = search_r - max(pr_cut, same_cut) = 4.20 - 2.35 = 1.85 Å`.
   - Store reference coordinates `x_nb_ref` at every neighbor-list build. Before every Stage-2 step `st`, compute the exact `SE(3)`- and permutation-invariant sum of the two largest per-atom displacements since `x_nb_ref` (`top2_disp_sum`). Rebuild the canonical neighbor list whenever:
     `st == 0 OR (st - last_nb_step) >= 32 OR top2_disp_sum >= (skin_margin - 1e-9)`.
   - By the triangle inequality, no omitted non-excluded pair can ever close to `<= 2.35 Å` before a rebuild occurs; trajectory matches every-step (`refresh_every = 1`) neighbor rebuild to exact `0.0 Å`.
4. **Split 1-3 Restraints (Universal Hard Wall + Physical Preservation)**:
   - **Universal All-1-3 Non-Collapse Hard Wall**: Applied unconditionally to **100% of canonical 1-3 pairs** (`topo["p13_i"], topo["p13_j"]`, regardless of initial distance, including initially `> 3.60 Å` pairs) whenever `d13 < 1.85 Å` (`k_hard13 = 1200.0`).
   - **Local Physical 1-3 Harmonic Restraint**: Applied strictly to pairs with initial Stage-1 distance `1.85 <= d13_s1 <= 3.60 Å`, preserving exact `d13_s1` (`k_13 = 150.0`).
5. **Execution Failure vs Completed-Infeasible Distinction**: `ok == False` designates an execution/precondition failure (e.g., degenerate anchor, non-finite coordinates); `ok == True` with `geom_after["feasible"] == False` designates `LOCALREL_COMPLETED_STILL_INFEASIBLE` (counted as geometry-evaluated infeasible, NEVER deliverable).

---

## E14. Upfront Strict Validation & Exact Order-Invariant Rational Accumulation for `R1–R4` (`v1.2` E5–E7 Refinement)
1. **Full Input Validation Before Any Early Return**:
   - Binary/contrast/alarm inputs (`exact_9cell_binary_contrast_v3`, `exact_4arm_interaction_v3`, `eval_r1_or_r2_alarm_v3`) validate **every** element upfront BEFORE any early exit: indicators MUST satisfy `v is None or (type(v) is int and v in (0, 1))` (strictly rejecting `bool`, `float`, `NaN`, `Inf`, or out-of-range integers); weights MUST all satisfy `type(w) is Fraction and w > 0` and `sum(weights) == Fraction(1)`.
   - `classify_7state_per_set_v3` validates `type(n_returned_geom_eval) is int and 0 <= n_returned_geom_eval <= 5`, unique strict-int `feasible_indices` in `0 .. n_returned_geom_eval - 1`, strict-int keys `0..4` in `raw_rank_scores_by_idx`, and `selected_complete_pr_dockq is None` OR finite non-bool real number in `[0.0, 1.0]` (malformed `PR-DockQ` raises a hard error rather than masquerading as `DELIVERED_EVAL_INCOMPLETE`).
2. **Exact Order-Invariant Rational Accumulation (`Fraction.from_float`) for `R3` & `R4`**:
   - Each validated finite FP64 slot delta `x ∈ [-1.0, 1.0]` is converted losslessly via `Fraction.from_float(x)` and summed in exact rational arithmetic (with exact rational denominator `10` for `R3` and exact `Fraction` cohort weights `w_i` for `R4`).
   - Exact rational admissible bounds are converted **once** at the final comparison to IEEE-754 FP64 (`float(min_adm_frac)`, `float(max_adm_frac)`) and compared with strict `<` against `-0.020` (`R3`) or `-0.010` (`R4`), with exact ties (`== -0.020`, `== -0.010`) classified as NOT triggered and zero ad-hoc epsilon. Exact rational strings AND final FP64 values are both persisted.
