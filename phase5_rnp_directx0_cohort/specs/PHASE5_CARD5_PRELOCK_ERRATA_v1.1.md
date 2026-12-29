# Phase 5 Card #5 Pre-Lock Errata v1.1 (Supersedes Conflicts in `v1.0` `06b6712a`)

> **Precedence**: `Errata v1.1` > `Pre-Lock v1.0` (`06b6712a80f2bf1d0b1dc6691ca61cde3d38987743a1b0d09481dc2fc2168fca`) > superseded draft `v0.1` (`23b05795`, retained untouched).
> **Authority Separation (Re-Affirmed)**: **Codex #2** certifies **ONLY** written statistical estimands, bias/multiplicity boundaries, and disclosure contracts (never grants engineering, network, installation, data-access, reference, map, weight, or GPU execution permission). **Codex #1** audits engineering, code/synthetic/mock verification, isolation, and stage-by-stage execution sign-offs.
> **Current Status**: **ZERO** network queries, installations, real `C5-0C` runs, reference/map reads, weights, or GPU runs are authorized by this document alone.

---

## 1. Cross-Cited Audit Receipts Closed by `Errata v1.1`

- **Codex #2 §120** (`RFM_discuss/codex2/TASK_LOG.md` §120, independent rational verification of `a10c3054` `M4` and 3 written clarifications).
- **Codex #1 §194** (`RFM_discuss/codex1/TASK_LOG.md` §194):
  - `work_codex1/p5_c5_replay194_s{1,2}.json` (reproducing `e8ac9742`, `3.739917 / 3.431533 s`);
  - `work_codex1/p5_c5_replay194_m{1,2}.json` (reproducing `a10c3054`, `0.180304 / 0.189904 s`);
  - `work_codex1/p5_c5_extra194.py` (`f4ef801267f3eeeeb00c3a4dd5fd5119dc1e2e5340d6fccf46d17614ee24cfd6`) -> `p5_c5_extra194.{a,b}.txt` (`7677fc396973f4cccc88992deec38da601ca3dffe17b196511701b3675064308`).

---

## 2. Statistical & Disclosure Clarifications (Closing Codex #2 §120 & Codex #1 §194.3 M4)

### 2.1 Three-Quantity Separation Under Missingness & Full 9-Cell Disclosure (Replaces `v1.0` §3.3 L111)
For any binary contrast `(Z, Y)` across the enrolled cohort $i \in \{1, \dots, N\}$ with fixed enrollment weights $w_i$ ($\sum_{i=1}^N w_i = 1$; either cluster-equal $w_i = \frac{1}{G n_g}$ or target-equal $w_i = \frac{1}{N}$), let $C = \{i : Z_i \in \{0, 1\} \land Y_i \in \{0, 1\}\}$ be the complete-pair index set:
1. **Empty-Cohort Boundary**: When $N = 0$ ($G = 0$), ALL point estimates and admissible ranges are strictly **`NO_ESTIMAND` (`UNDEFINED`)** — NEVER `[0, 0]`. When $G = 1$, cross-cluster robustness is explicitly recorded as **`NONE_G_EQ_1`**.
2. **Full 9-Cell Count & Original-Weight Table (NEVER Collapsed into a Single `missing` Count)**: Always report exact case count AND sum of original enrollment weights $w_i$ for each of the **9 disjoint cells**:
   **`00`, `01`, `10`, `11`, `0?`, `1?`, `?0`, `?1`, `??`**
   so that every reader can algebraically verify exact worst/best bounds from the published table alone.
3. **Strict Separation of Three Distinct Quantities (NEVER Conflated!)**:
   - **`D = \sum_{i \in C} w_i`**: observed complete-pair total original weight (`0 <= D <= 1`);
   - **`A = \sum_{i \in C} w_i (Y_i - Z_i)`**: **observed complete-pair contribution** to the full cohort (equivalently `(n01 - n10) / N` in target-equal weighting). When $D < 1$, `A` is **ONLY** the known contribution of complete pairs — NEVER called a full-cohort point effect (missing pairs are NOT implicitly zero!);
   - **`A / D`** (defined iff $D > 0$, else `UNDEFINED`): **original-weight-renormalized complete-pair conditional mean** (describing subset $C$ ONLY);
   - **`Missingness Admissible Range`**: exact worst/best algebraic range over the full cohort,
     $$\left[\sum_{i=1}^N w_i (Y_i^{\text{lo}} - Z_i^{\text{hi}}),\ \sum_{i=1}^N w_i (Y_i^{\text{hi}} - Z_i^{\text{lo}})\right]$$
     where known states map to `[v, v]` and `?` maps to `[0, 1]` (explicitly labeled **missing-data admissible range, NOT a confidence interval**). Whenever the admissible range is non-degenerate ($D < 1$), full-cohort direction is governed **strictly by this admissible range**!
   - *Required illustrative boundary (Codex #2 §120)*: With 2 clusters of sizes `1` and `4` — `(0,1)` in cluster 1, and `(1,0), (1,?), (1,?), (1,?)` in cluster 2 — cluster-equal weighting gives `A = 3/8`, `D = 5/8`, `A/D = 3/5`, yet the exact full-cohort admissible range across all 8 completions is `[0, 3/8]` (so `A/D = 3/5` lies strictly **outside** the full-cohort admissible range!), while target-equal weighting gives `A = 0`, `D = 2/5`, `A/D = 0`, admissible range `[-3/5, 0]`. Therefore all three quantities (`A`, `A/D`, and full-cohort admissible range) MUST be published side by side for both cluster-equal and target-equal weightings.
4. **Leave-One-Cluster-Out Sensitivity**: Computed separately per weighting scheme with its own denominator, retaining wholly or partially missing clusters (NEVER dropping a missing cluster!). Whenever a leave-one-out admissible range includes `0` (`lo <= 0 <= hi` with `lo < hi`), its direction is recorded as **`SPANS_ZERO / INDEFINITE`** (NEVER forced to `+` or `-`).
5. **Subset Weights & Three-Way Decomposition Scope (`v1.0` L117–118)**:
   - For every subset (`(OFF, Seq2D)` valid, 3-column common support `(B, S, C)`), explicitly report BOTH the total original enrollment weight $D_{\text{sub}}$ and whether subset summaries are unnormalized contributions (`A_sub`) vs renormalized conditional means (`A_sub / D_sub`).
   - Three-way decomposition `S - C = (S - B) - (C - B)` applies strictly on the common support under identical weights and identical scale; even concordant signs (`S - B > 0` and `S - C > 0`) do **NOT** by themselves prove a unique biological mechanism.

### 2.2 Dual-Set Kleene 3-Valued Conjunction, Partial Candidates & Primary Scalar (`v1.0` L108–109)
1. **Primary Multi-Interface Scalar**: The `>= 0.23` complex threshold in `v1.0` L109 refers strictly to **`PR_DockQ_equal2`** (equal-weight mean DockQ across all native Protein–RNA interfaces in Bio-Assembly #1). Any composite/weighted DockQ is secondary only. Missing interfaces or unassessed scores remain `MISSING / UNKNOWN` and are **NEVER** filled with `0.0`.
2. **Exact Per-Set Status & Partial-Candidate Distinction**: For each `(target, arm, set ∈ {u, v})`, evaluate candidate delivery status strictly before scoring:
   - **`DELIVERED_PASS` (`set = 1`)**: all `S = 5` candidates returned and evaluated for geometry, `>= 1` geometry-feasible candidate exists, and the blind `ranking_score`-selected Top-1 (smallest `sample_idx` tie-break) achieves `PR_DockQ_equal2 >= 0.23`;
   - **`DELIVERED_FAIL_SCORE` (`set = 0`)**: all `S = 5` candidates returned and geometry-evaluated, `>= 1` feasible candidate exists, and Top-1 achieves `PR_DockQ_equal2 < 0.23`;
   - **`NO_SOLUTION_ALL_5_INFEASIBLE` (`set = 0`)**: all `S = 5` candidates returned and geometry-evaluated, and **all 5/5** fail hard geometry gates (recorded as `set = 0` in the delivery-inclusive binary outcome, and NEVER recorded as measured continuous `0.0`!);
   - **`PARTIAL_CANDIDATES_MISSING` (`set = ?`)**: `< 5` candidates returned/evaluated (even if the evaluated subset are all infeasible!) -> remains **`?` (`UNKNOWN`)** for the primary binary outcome while disclosing exact `n_eval / 5` and candidate statuses;
   - **`UNEXECUTED_OR_EVAL_FAILED` (`set = ?`)**: run aborted or reference evaluation failed -> remains **`?` (`UNKNOWN`)**.
   - Additionally, reporting the raw `PR_DockQ_equal2` of the geometry-filtered Top-1 MUST be explicitly labeled **`score_of_geometry_filtered_top1`** (NEVER called "unfiltered Top-1"; true unfiltered `ranking_score` Top-1 is reported only in a clearly separated auxiliary column).
3. **Exact Dual-Set Kleene 3-Valued Conjunction (`Y = S_u AND_3 S_v`)**:
   - **`Y = 0`** if **`S_u == 0` OR `S_v == 0`** (even if the other set is `?`, because confirmed failure on one set definitively falsifies "both sets pass");
   - **`Y = 1`** iff **`S_u == 1` AND `S_v == 1`**;
   - **`Y = ?`** otherwise (`(1, ?)`, `(?, 1)`, `(?, ?)`).
   - Always co-report per-set `(S_u, S_v)` status codes alongside `Y`.

### 2.3 Concrete Gate 1 Frame Parameters, Exposure Strata & Exact Deduplication (`v1.0` L34, L49–63, L143)
1. **Concrete Gate 1 Recruitment Window & Budget Cap (Pre-Locked Before Any Network Call)**:
   - Fixed retrospective release window: **`[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)`** (12 full UTC calendar months on initial public release date), explicitly classified as a **prospective locked analysis over a fixed retrospective release window** — **NEVER** claimed as "future blind releases"!
   - Complete enumeration of the entire window (zero result-driven window expansion), deterministic ordering by **`(initial_release_utc, canonical_pdb_id)`**, pre-locked budget cap **`N_cap = 12`** qualified entries after pre-screening & deduplication. If same-day ties occur at rank 12, keep the lexicographically smallest `canonical_pdb_id`s up to 12 and record exact same-day overflow count; if `< 12` qualified entries exist, retain exact enrolled count without expanding the window.
2. **Exact Exposure Strata & Clean-Cohort Membership (Replaces `v1.0` L49–51 Ambiguity)**:
   Using full symmetric **ID + obsolete-alias closure intersection** `(entry_id ∪ entry_aliases) ∩ (ledger_ids ∪ ledger_aliases)` against the frozen approved public exposure manifest (never scanning restricted paths):
   - **`EXPOSED_DIRECT_ID_OR_ALIAS`**: excluded from clean cohort (recorded in funnel);
   - **`EXPOSED_EXACT_COMPOSITION_DERIVED`**: exact `(polymer_type, canonical_seq_sha256, ba1_copy_count)` match to an exposed entry -> excluded from clean cohort (recorded in funnel);
   - **`ISOLATED_EXPOSURE_UNKNOWN`**: missing alias/sequence provenance or known historical ledger gap -> **isolated and excluded from clean denominator** (NEVER merged into "not detected in audited ledger"!);
   - **`NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER`**: eligible for clean cohort enrollment; if sharing only a homology/Rfam edge with an exposed historical entry (verified in Gate 2 when sequences/tools are locked), explicitly flagged `historical_family_overlap = True/False` as a disclosed stratum (not silently concealed!).
3. **Deduplication Relationship to `N_enrolled` (`v1.0` L56)**:
   - Duplicate canonical IDs, alias duplicates of an earlier entry, and exact composition duplicates (`(polymer_type, canonical_seq_sha256, ba1_copy_count)`) are deduplicated **prior to finalizing `N_enrolled`** (retaining strictly the earliest `(initial_release_utc, canonical_pdb_id)` and logging every removed duplicate in the funnel). Every entry in `N_enrolled` has a strictly unique canonical ID and unique composition.
4. **Two-Stage Cohort Lock (`Gate 1` Metadata -> `Gate 2` Real Homology Graph)**:
   - If Gate 1 executes metadata-only (prior to `MMseqs2` / `Rfam` installation in Gate 2), Gate 1 freezes the **immutable `N_enrolled` entry list**, and Gate 2 computes and freezes the **connected components $G$ and primary cluster weights $w_i = 1/(G n_g)$** strictly BEFORE any model execution (mock NW clustering NEVER substitutes for real `MMseqs2`!).
   - Where pairwise homology/family relations remain `UNKNOWN`, cluster weights reflect **strictly the recorded known graph** (`UNKNOWN` is NEVER equated to proven non-edge). Any relationship discovered post-enrollment is disclosed separately without retroactively modifying primary enrollment weights.

---

## 3. Engineering Corrections Locked Into Gate 0 `v3` / `mock_v2` (Closing Codex #1 §194.2–3)

1. **`T1` Stabilized Softmin (library component; disabled in `C5-1` mainline)**: Never drop terms on `lam * shifted > 745.0`; retain all finite `lam * shifted` terms so `log_p - lam * shifted` handles extreme skewed priors such as `d=(0,800), w=(1e-200,1e200), λ=1 -> E=800, grad≈(2.73e-53, 1)` cleanly, handling only true FP64 multiplication overflow (`not isfinite(lam * shifted)`) while preserving `d_min` support; small-`λ` remainder bound explicitly stated as `exp(|x|) * |x|^9 / 11!`.
2. **`T3/T4` Adapter, Early Shape Validation & Exact 200-Step `S=5` Schedule**:
   - C1' adapter requires an **independent** expected `(entity_id, instance_id, seq_len)` table AND an **independent** `atom -> token -> chain` reverse map with strict non-bool `int` type checks (failing closed if an entire expected RNA copy has all atoms invalid!).
   - `apply_rna2d_direct_x0_step` validates ALL tensor shapes and static parameters BEFORE `mu_2d == 0` / window early returns.
   - Trajectory parity verified on BOTH the stress schedule AND the exact Protenix 200-step `S = 5`, `chunk_size = 2` (tail chunk size `1`, active steps `90..159` = `70` active steps, tail `40` unguided steps) schedule, reporting cumulative displacement and capped fraction numerators/denominators separately.
3. **`T5` Partition-Function DP & Scoped Non-Crossing Shuffled-2D**:
   - DP selector quantizes probabilities (`q_p = round(p * 10000)`) BEFORE applying integer threshold `q_p >= q_tau` (`0.49999 -> 5000 >= 5000` selected!).
   - Shuffled-2D locks ONE unique seed domain **`PHASE5_CARD5_SHUFFLED2D_V1`**, **full 64-hex SHA-256** digests, default **`max_span_tol = 3`**, and explicitly scopes `NO_MATCHED_SHUFFLE_PROVEN_INFEASIBLE` to the locked per-slot `(pair_type, span ± max_span_tol)` non-crossing + dual-end `±1` exclusion domain.
4. **Gate 1 Transport & Consistency Contract (§194.4)**:
   - Duplicate entry IDs across pages, missing pages, or revision conflicts fail closed (duplicates NEVER offset missing records). Record BOTH raw response-byte SHA-256 and canonical re-serialized SHA-256 per page.
   - Separate strict transport payload fields (recursive type & key whitelist rejecting nested dicts/forbidden fields, `ba1_assembly_id == "1"`, non-bool `int` counts) from derived annotation tables (`is_viral_flags`, `rfam_families`).
   - Do NOT assume remote RCSB endpoints provide a transactional `snapshot_id`, permanent sort order, or direct `BA1` copy count without prior schema verification: where no server snapshot token exists, perform a **two-pass full-window ID/version consistency check** (`pass1 == pass2`, explicitly labeled **observed consistency, NOT transactional snapshot**) and accept only proven polymer-instance counts (NEVER pulling transform matrices or coordinates to infer copy counts!).
