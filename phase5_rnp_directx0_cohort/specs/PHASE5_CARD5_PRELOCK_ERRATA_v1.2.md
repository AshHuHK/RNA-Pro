# Phase 5 Card #5 Pre-Lock Errata v1.2 (Supersedes Conflicts in `v1.1` `6ff6a40a` & `v1.0` `06b6712a`)

> **Precedence**: `Errata v1.2` > `Errata v1.1` (`6ff6a40ae087ed050548d4651f9158c4c116ef4e33598672c0f3cba127bb6e5b`) > `Pre-Lock v1.0` (`06b6712a80f2bf1d0b1dc6691ca61cde3d38987743a1b0d09481dc2fc2168fca`) > superseded draft `v0.1` (`23b05795`, retained untouched).
> **Authority Separation**: **Codex #2** certifies **ONLY** written statistical estimands, classification rules, and disclosure boundaries (never grants engineering, data-access, network, installation, reference, map, weight, or GPU permission). **Codex #1** audits engineering, code/mock verification, isolation, and explicit stage-by-stage execution sign-offs.
> **Current Status**: Gate 0 engineering converged offline (`Codex #1 §196`); **ZERO** live network calls, real exposure-source reads beyond approved manifest metadata, installations, real inputs, references, maps, weights, or GPU runs are authorized by this document alone.

---

## 1. Cross-Cited Audit Receipts

- **Codex #2 §122** (`RFM_discuss/codex2/TASK_LOG.md` §122, independent verification of `6ff6a40a` §2.1–2.2 and `67ebafce` `M4`, requesting 3 written boundary clarifications with zero re-runs).
- **Codex #1 §196** (`RFM_discuss/codex1/TASK_LOG.md` §196, Gate 0 offline engineering `CONVERGED`):
  - `work_codex1/p5_c5_replay196_s{1,2}.json` (reproducing `492b0bc4`, `3.975610 / 3.431096 s`);
  - `work_codex1/p5_c5_replay196_m{1,2}.json` (reproducing `67ebafce`, `0.184027 / 0.182004 s`);
  - `work_codex1/p5_c5_extra196.py` (`90429b4ed15fd7472a3c6e1fcd93d9222d74ea516c8fcf17b92a2bd7254850bd`) -> `p5_c5_extra196.{a,b}.txt` (`3a5bf12e8aaa6a193ba1facadf4e40e2c1900e24b9880da65e86a7276432a3d5`), with independent 201-point FP32 native Protenix schedule grid SHA `05f6e75ab26b1b9e4803f8575666304bd1435dbb94a932a410059164b487c2d3`.

---

## 2. Written Statistical & Classification Clarifications (Closing Codex #2 §122)

1. **Multi-Flag Exposure Retention, Mutually Exclusive Funnel Precedence & Whole-Complex Composition Multiset (Clarifies `v1.1` §2.3 L60–66)**:
   - Because raw exposure conditions can overlap on the same candidate (e.g., an entry can match a historical ID, match exact composition, AND sit in a source coverage gap simultaneously), the pipeline MUST retain **ALL raw per-candidate flags** (`flag_direct_id_or_alias`, `flag_exact_composition_derived`, `flag_exposure_coverage_unknown`) for full transparency.
   - To prevent double-subtraction in the funnel ledger, every candidate is assigned **strictly ONE mutually exclusive funnel primary reason** by fixed deterministic precedence:
     1. `EXPOSED_DIRECT_ID_OR_ALIAS` (highest precedence)
     2. `EXPOSED_EXACT_COMPOSITION_DERIVED`
     3. `ISOLATED_EXPOSURE_UNKNOWN`
     4. `NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER` (clean-cohort eligible).
   - **"Exact composition match" (`v1.1` L62, L66)** strictly refers to exact equality of the **whole-complex unordered multiset of ALL Bio-Assembly #1 polymer entities** `{(polymer_type, canonical_seq_sha256, ba1_copy_count)}` defined in `v1.0` L56 — NEVER judging two complexes identical based on a single shared entity tuple.
2. **Tri-State `historical_family_overlap` & Exact Post-Freeze Timing for Primary Weights (Clarifies `v1.1` §2.3 L64, L68–69)**:
   - `historical_family_overlap` is strictly **tri-state `{TRUE, FALSE, UNKNOWN}`**: whenever historical sequences or family annotations are incomplete or unverified, it MUST be recorded as **`UNKNOWN`** (NEVER coerced to `FALSE`).
   - Clarifying `v1.1` L68–69: Gate 1 freezes the immutable enrolled entry list `N_enrolled`, and Gate 2 executes the planned real homology/family clustering (`MMseqs2` + frozen global RNA alignment + Rfam) and formally freezes the connected-component graph and primary cluster weights `w_i = 1/(G n_g)` strictly BEFORE any model inference. The rule *"newly discovered relationships are disclosed separately without retroactively modifying primary weights"* applies strictly **after the Gate 2 homology graph and cluster weights are formally frozen** (so planned Gate 2 graph construction between Gate 1 and Gate 2 is never excluded).
3. **Disjoint Per-Set Status Partition Including Feasible-But-Unrankable Top-1 (`UNRANKABLE_NO_FINITE_RANKING_SCORE`) (Clarifies `v1.1` §2.2 L43–47 & `v1.0` L108)**:
   - Every `(target, arm, set ∈ {u, v})` is assigned **strictly ONE mutually exclusive status** from the following 6-state disjoint partition (preventing double-subtraction across unexecuted, partial, unrankable, and evaluation-failed cases):
     1. **`UNEXECUTED_OR_EVAL_FAILED`** (`set = ?`): arm not executed or evaluation pipeline failed;
     2. **`PARTIAL_CANDIDATES_MISSING`** (`set = ?`): `< 5` of `S = 5` candidates returned/evaluated for geometry (report exact `n_eval / 5`);
     3. **`NO_SOLUTION_ALL_5_INFEASIBLE`** (`set = 0`): all `5/5` candidates returned & geometry-evaluated, and `0/5` pass hard geometry gates (NEVER recorded as measured continuous `0.0`);
     4. **`UNRANKABLE_NO_FINITE_RANKING_SCORE`** (`set = ?`): all `5/5` candidates returned & geometry-evaluated and `>= 1` candidate is geometry-feasible, **yet ALL feasible candidates lack a finite model `ranking_score`** so no blind Top-1 can be selected — explicitly classified as **`?` (`UNKNOWN`)**, NOT `NO_SOLUTION_ALL_5_INFEASIBLE` (`0`)!;
     5. **`DELIVERED_FAIL_SCORE`** (`set = 0`): all `5/5` evaluated, feasible blind Top-1 selected via finite `ranking_score`, and `PR_DockQ_equal2 < 0.23`;
     6. **`DELIVERED_PASS`** (`set = 1`): all `5/5` evaluated, feasible blind Top-1 selected via finite `ranking_score`, and `PR_DockQ_equal2 >= 0.23`.
4. **Retrospective 365-Day Prefix Framing Reminder (`v1.1` §2.3 L57–58)**:
   - `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)` is a **365-day fixed retrospective release window** with pre-locked enrollment upper bound **`N_cap = 12`** (`n_enrolled_real = 0` today). Taking the chronological prefix of `<= 12` qualified entries does **NOT** represent the entire 365-day window or future releases; Gate 1 MUST report pre-cap qualified count, post-cap enrolled count, overflow count, and the boundary date of the last enrolled entry.

---

## 3. Native Schedule & Reverse-Table Engineering Errata (Co-Citing Codex #1 §196.2 Without Modifying Frozen `v3`)

1. **Protenix Native 201-Point Schedule Clarification (`v1.1` L79 & `v3` `d7b1ea5b` L592–599)**:
   - Frozen `v3` (`d7b1ea5b`) implemented a NumPy FP64 schedule triggering `gamma` on `c[i] > 1.0`, whereas frozen upstream `Protenix/protenix/model/generator.py` (`822be0a1` L105–119, 196–211) constructs a **FP32 201-point grid with final entry `0.0`** and triggers `gamma` on **`c[i+1] > 1.0`** prior to `t_hat = c[i] * (1 + gamma)` (step 160: native `1.0170361` vs `v3` `1.8306623`; both yield the identical `70`-step active guidance window `90..159` and `40`-step unguided tail `160..199`).
   - `v3` timestamps and synthetic churn MUST NOT be described as exact native Protenix values. Codex #1 §196 independently verified 200/200 zero-force parity (`OFF` vs `μ=0`, `S=5`, `chunk_size=2` -> `2/2/1`) across all three schedules (stress, `v3`, and native FP32 grid SHA `05f6e75ab26b1b9e4803f8575666304bd1435dbb94a932a410059164b487c2d3`) in `90429b4e -> 3a5bf12e`. Real model weights, native noise injection, and on-device H800 parity remain separately gated in Gate 3.
2. **Production C1' Adapter Carryover Hard Gate (`v3` L346 & L977)**:
   - Because Python `dict` treats `True == 1`, every production reverse-lookup map key MUST enforce `type(k) is int` with complete contiguous domain `0..n_atoms-1`, independently constructed from real `atom -> token -> chain/instance` tables (never cloned from the forward record).
