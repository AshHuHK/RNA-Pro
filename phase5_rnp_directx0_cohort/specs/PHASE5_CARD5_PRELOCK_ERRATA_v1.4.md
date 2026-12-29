# Phase 5 Card #5 Pre-Lock Errata v1.4 — Exact Canonical Equivalence Contrapositives, Closed Two-Path Classification & Information-Boundary Clarification

> **Precedence**: `Errata v1.4` > `Errata v1.3` (`410c11de204458282aeb69ffc074245b9d5e296e5d86d0ab29590da85af33136`) > `Errata v1.2` (`5b3583dd7c1052ab950271069a59230eeceafd4e1ef01c2254cb83b5756c5b7e`) > `Errata v1.1` (`6ff6a40ae087ed050548d4651f9158c4c116ef4e33598672c0f3cba127bb6e5b`) > `Pre-Lock v1.0` (`06b6712a80f2bf1d0b1dc6691ca61cde3d38987743a1b0d09481dc2fc2168fca`) > superseded draft `v0.1` (`23b05795`, retained untouched).
> **Strict Pre-Window Lock Integrity**: Frozen **STRICTLY BEFORE ANY FULL-WINDOW QUERY** over `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)` (`n_enrolled_real = 0`; zero new window candidates observed; prior historical gap audit `097b3dce` and single known-exposed `9ZIF` 2-POST schema probe `0d21f5f1` are explicitly acknowledged as pre-existing context).
> **Authority Separation**: **Codex #2** reviews **ONLY** written statistical estimands, cohort/track definitions, and disclosure boundaries (never verifies actual access history, engineering, data access, networking, or execution). **Codex #1** audits offline engineering, code/mock verification, and boundary integrity.

---

## 1. Cross-Cited Audit Receipts Addressed by `Errata v1.4`

- **Codex #2 §126** (`STATUS: CONTINUE` on `Errata v1.3` `410c11de`) — closes every single written statistical, equivalence, two-path closure, dual-track denominator, and information-boundary defect raised in §126.
- **Codex #1 §216** (`440fd69d → 59d39820` on `0d21f5f1` / `6fd0cadb` + §216.2–3 offline gates for 56-ID enrichment and Gate 1 `v4`).

---

## 2. Exact Dual-Track Framing, Query States & Non-Additive Denominator Accounting (Closing Codex #2 §126 Intro)

1. **Non-Inheritance of "Original Prospective" or "Independent Validation" Status**:
   - **Track 2 (`N_ledger56_desc`, `N_cap = 12`)** is explicitly a **post-gap-discovery, pre-full-window-query finite descriptive cohort track** created after discovering unbounded historical coverage gaps (`GAP_DAY1_SHA_MISMATCH`, `GAP_UNPROJECTED_PHASE1_3`, `GAP_MANUAL_VIEWS_OFFLINE`).
   - Track 2 **NEVER** inherits the labels "original prospective pre-lock protocol", "strict clean", "globally unseen", or "independent validation".
2. **Explicit Separation of Three Query/Enrollment States**:
   - Every Gate 1 and Gate 3 ledger MUST explicitly distinguish:
     1. `NOT_YET_QUERIED` (full-window query has not executed; currently active, `n_enrolled_real = 0`);
     2. `INCOMPLETE_QUERY_HALTED` (full-window query halted early due to transport/schema/budget/drift failure — NOT a valid enrollment ledger and CANNOT be interpreted as `N = 0`);
     3. `COMPLETE_ENUMERATION_ZERO_ENROLLED` (full-window two-pass enumeration completed cleanly with zero enrolled candidates in that track → `NO_ESTIMAND`).
3. **Structural Emptiness Interpretation for Track 1**:
   - Whenever any unbounded gap applies to all window candidates, **`Track 1 (N_clean_strict) = 0`** is a **structural empty set caused by insufficient historical auditability**, and **CANNOT** be used to infer "no eligible candidates exist in the window" or "the model is ineffective".
4. **Separate Non-Additive Dual-Track Accounting**:
   - In every Gate 1 funnel and Gate 3 report:
     - **Track 1 (`N_clean_strict`)** is ALWAYS listed first;
     - Track 1 and Track 2 separately report their own pre-cap qualified count, post-cap enrolled count, overlap count `|Track1 ∩ Track2|`, separate Gate 2 clusters & weights, and separate raw multi-flags + disjoint primary reasons;
     - Track 1 and Track 2 are **NEVER summed**, **NEVER treated as independent replicates**, and Track 2 is **NEVER used to backfill Track 1**;
     - If both tracks yield `0` after complete enumeration, **both** report `NO_ESTIMAND`.
5. **Non-Coverage Disclaimer on `56` and `15/16`**:
   - `56` is strictly the count of unique canonical PDB IDs extracted from the `15/16` named public source files matching their pinned SHAs in `097b3dce`; NEITHER `56` nor `15/16` measures or estimates the coverage fraction of all historical exposures!

---

## 3. Exact Locked Canonical Equivalence Definition & Sound Contrapositive Incompatibility Rules (Closing Codex #2 §126 Item 1)

This section **supersedes `Errata v1.3` §2.2 L37–41 and §3 L71** to eliminate any mismatch between raw sequence strings and canonical equivalence.

### 3.1 Single Locked Whole-Complex BA1 Composition Equivalence Definition (Restoring Exact Alignment with `v1.0` L56 & `v1.2` L28)
- **Canonical Sequence Representation (`canonical_seq_sha256`)**:
  - For every polymer entity (both window candidates and historical entries), the **sole locked sequence representation** for BA1 composition equivalence is:
    $$\text{canonical\_seq} := \text{strip\_ascii\_whitespace\_and\_uppercase}(\texttt{entity\_poly.pdbx\_seq\_one\_letter\_code\_can})$$
    $$\texttt{canonical\_seq\_sha256} := \text{SHA-256}(\text{UTF-8}(\text{canonical\_seq}))$$
    valid ONLY when `pdbx_seq_one_letter_code_can` is a non-null string whose stripped canonical form is non-empty.
  - **Whole-Complex BA1 Equivalence**: Two entries have equal whole-complex BA1 composition **if and only if** their BA1 (`assembly_id == "1"`) unordered multisets of `(norm_poly_type, canonical_seq_sha256, total_ba1_copy_count)` are identical (summing `copy_count` over all BA1 polymer instances sharing the same `(norm_poly_type, canonical_seq_sha256)`).
  - Raw `pdbx_seq_one_letter_code` strings and raw/canonical string lengths are **NEVER** used to define or refute composition equivalence (e.g., two raw strings differing only by whitespace or modified-residue encoding such as `(MSE)` vs `M` can map to the identical `canonical_seq`, so raw inequality or raw-length inequality is NOT a valid contrapositive!).

### 3.2 Three Mathematically Sound Contrapositives for `UNPROVEN_BA1` Historical Entries
For a window candidate `C` with **proven Protein+RNA-only BA1 composition** (`C.C_p >= 1, C.C_r >= 1, C.C_dna == 0, C.C_hyb == 0, C.C_p + C.C_r == C.C_tot`, exact `{(norm_poly_type, canonical_seq_sha256, copy_count)}`) and an audited historical entry `H` in the 56-ID ledger whose exact BA1 multiset is not `PROVEN_BA1`, composition collision with `H` may be ruled out **ONLY** by one or more of the following **exact logical contrapositives** (every field checked at the exact same RCSB `assembly_id == "1"` / entry level, integer type, and locked canonical definition):

1. **(N1) Proven Non-Protein+RNA-Only BA1 Polymer-Type Composition**:
   - `H` has a unique `assembly_id == "1"` record with non-null, non-negative integer `rcsb_assembly_info` counts (`C_tot, C_p, C_r, C_dna, C_hyb`) proving `C_dna > 0` OR `C_hyb > 0` OR `C_p < 1` OR `C_r < 1` OR `(C_p + C_r) < C_tot`.
   - *Soundness*: Any entry sharing `C`'s proven Protein+RNA-only BA1 multiset MUST have `C_dna == 0`, `C_hyb == 0`, `C_p >= 1`, `C_r >= 1`, and `C_p + C_r == C_tot`.
2. **(N2) Proven BA1 Polymer-Type Instance-Count Sum Inequality**:
   - `H` has a unique `assembly_id == "1"` record with non-null, non-negative integer `rcsb_assembly_info` count(s) proving `H.C_p != C.C_p` OR `H.C_r != C.C_r` OR `H.C_tot != C.C_tot`.
   - *Soundness*: Equal BA1 multisets of `(norm_poly_type, canonical_seq_sha256, total_ba1_copy_count)` mathematically imply equal total protein instances, equal total RNA instances, and equal total polymer instances in BA1 (even if one canonical sequence were split across multiple PDB entities!).
   - *Explicitly Excluded Non-Contrapositives*: **`polymer_entity_count`** (can differ when two entities share a canonical sequence), **`polymer_monomer_count`** (can differ from canonical sequence length under multi-letter chromophores/linked monomers such as `CRO -> SYG`), raw `pdbx_seq_one_letter_code`, and raw string lengths are **PROHIBITED** as contrapositive exclusion criteria!
3. **(N3) Proven Complete-Enumeration Canonical-Entity Absence**:
   - Applicable **ONLY** when `H`'s entry-level polymer entity enumeration is **proven complete**:
     - `H.rcsb_entry_container_identifiers.polymer_entity_ids` is a non-null, non-empty list of unique entity IDs; AND
     - `H.polymer_entities` is non-null, has no duplicate `entity_id`, and its exact set of `entity_id`s equals `set(H.polymer_entity_ids)` (zero truncation, zero missing entities); AND
     - EVERY entity in `H.polymer_entities` has non-null valid `entity_poly.type` and non-null, non-empty stripped `entity_poly.pdbx_seq_one_letter_code_can` yielding `(norm_poly_type, canonical_seq_sha256)`.
   - Under proven completeness, if at least one `(norm_poly_type, canonical_seq_sha256)` with positive copy count in `C`'s proven BA1 does **NOT** belong to `H`'s complete entry set `{(norm_poly_type, canonical_seq_sha256)}`, then `H`'s BA1 multiset CANNOT equal `C`'s BA1 multiset.
   - *Soundness*: Every positive-copy entity in `H`'s BA1 MUST originate from `H`'s complete set of entry polymer entities; partial/truncated/null entity lists NEVER qualify for `(N3)`.

### 3.3 Independence of Sufficient Contrapositives & Non-Conflation of Failure-to-Rule-Out with Match
- **Independent Sufficiency**: Missing or incomplete evidence for one rule (e.g., `H` lacks complete entity sequences so `(N3)` cannot run, or `H` lacks `assemblies` so `(N1)`/`(N2)` cannot run) does **NOT** invalidate another rule whose own preconditions are fully proven!
- **Strict Tri-State Semantics**:
  - `EXACT_MATCH` is emitted **ONLY** when `H` is `PROVEN_BA1` (complete entity enumeration, proven non-ambiguous BA1 canonical multiset) and `H`'s canonical BA1 multiset equals `C`'s.
  - `RULED_OUT` is emitted **ONLY** when `H` is `PROVEN_BA1` with unequal canonical BA1 multiset OR at least one of `(N1)`, `(N2)`, `(N3)` holds with fully proven preconditions.
  - Otherwise — including any null, truncated, incomplete, or conflicting record — the pairwise composition comparison MUST return **`UNKNOWN`** (NEVER "ruled out" and NEVER "matched"!).

---

## 4. Closed Two-Path Classification & Complete Gap Applicability Matrix (Closing Codex #2 §126 Item 2)

### 4.1 Complete Gap Applicability Matrix (Adding Unchased Intermediate Alias Hops)
| Gap ID | Source / Nature | Status | Direct ID/Alias Applicability | Exact BA1 Composition Applicability |
|---|---|---|---|---|
| `GAP_DAY1_SHA_MISMATCH` | `EXECUTION_REPORT_DAY1_AND_G_STAGE1_2.md` (disk SHA ≠ `f87402d6`) | `PENDING_UNPARSED` | `POSSIBLY_APPLICABLE_UNBOUNDED` | `POSSIBLY_APPLICABLE_UNBOUNDED` |
| `GAP_UNPROJECTED_PHASE1_3` | Unlisted Phase 1–3 inventories & unapproved extra trials | `PENDING_UNLISTED` | `POSSIBLY_APPLICABLE_UNBOUNDED` | `POSSIBLY_APPLICABLE_UNBOUNDED` |
| `GAP_MANUAL_VIEWS_OFFLINE` | Unrecorded manual candidate inspections & unverified offline aliases | `PERMANENT_UNKNOWN` | `POSSIBLY_APPLICABLE_UNBOUNDED` | `POSSIBLY_APPLICABLE_UNBOUNDED` |
| `GAP_UNCHASED_INTERMEDIATE_ALIAS_HOPS` | Multi-hop obsolete/supersede chains whose intermediate IDs lie outside `{window ∪ 56 audited IDs}` (since `obs_spr` edges are NEVER chased to fetch new IDs!) | `OUT_OF_DECLARED_OBS_SPR_SCOPE` | `POSSIBLY_APPLICABLE_OUT_OF_DECLARED_SCOPE` (observed alias closure proves observed connectivity only; NEVER proves absence of unobserved paths!) | `NOT_APPLICABLE` |
| `GAP_LEDGER56_ALIAS_METADATA_UNRESOLVED` | Any of the 56 audited IDs or candidate with unparsed/malformed/missing alias query record, or window-level alias identity ambiguity | `PER_ENTRY_EVALUATED_WITHIN_56` | `TRIGGERS_IDENTITY_PATH_UNKNOWN_WITHIN_56` | `INDEPENDENT_OF_COMPOSITION_PATH` |
| `GAP_LEDGER56_UNPROVEN_BA1` | Any of the 56 audited IDs whose BA1 canonical multiset is unproven after public RCSB lookup | `PER_ENTRY_EVALUATED_WITHIN_56` | `INDEPENDENT_OF_IDENTITY_PATH` | `RULED_OUT_ONLY_BY_N1_N2_N3_ELSE_UNKNOWN` |

### 4.2 Closed 3×3 Two-Path Classification Within Audited-56-ID Scope (Superseding `Errata v1.3` §2.3 L54–59)
For every window candidate `C`, BOTH exposure pathways are evaluated independently within the declared 56-ID audited scope (observed RCSB `pdbx_database_PDB_obs_spr` edges of `{window ∪ 56 audited IDs}` + `097b3dce` aliases; canonical BA1 multiset + `(N1)-(N3)` across all 56 audited IDs), producing two explicit tri-state flags:
- **`identity_path_within_56 ∈ {HIT, UNKNOWN, RULED_OUT_WITHIN_DECLARED_OBS_SPR_SCOPE}`**:
  - `HIT`: `C`'s canonical ID or observed bidirectional transitive alias component intersects any of the 56 audited IDs or their observed aliases.
  - `UNKNOWN`: Not `HIT`, AND (a) any alias metadata for `C` or any of the 56 audited IDs is unresolved/unparsed/incomplete/explicitly marked unknown, OR (b) `C` has window-level alias identity ambiguity (shares a non-exposed alias component with another distinct window entry). *(Note: a valid RCSB GraphQL response returning `pdbx_database_PDB_obs_spr: null` or `[]` indicates zero recorded `obs_spr` rows on that entry within the declared RCSB check, and is explicitly accompanied by `GAP_UNCHASED_INTERMEDIATE_ALIAS_HOPS` rather than claiming unobserved paths do not exist.)*
  - `RULED_OUT_WITHIN_DECLARED_OBS_SPR_SCOPE`: Neither `HIT` nor `UNKNOWN` (all 56 audited IDs and `C` have valid, complete declared `obs_spr` audit records with zero component intersection and zero window ambiguity).
- **`composition_path_within_56 ∈ {HIT, UNKNOWN, RULED_OUT_WITHIN_56}`**:
  - `HIT`: `C` has a proven BA1 canonical multiset matching at least one `PROVEN_BA1` entry among the 56 audited IDs.
  - `UNKNOWN`: Not `HIT`, AND (`C`'s own BA1 composition is unproven OR at least one of the 56 audited IDs returns `UNKNOWN` under §3.2–3.3).
  - `RULED_OUT_WITHIN_56`: `C`'s own BA1 composition is proven AND every one of the 56 audited IDs returns `RULED_OUT` (via unequal `PROVEN_BA1` or proven `(N1)`/`(N2)`/`(N3)`).

#### Exact Exhaustive 9-Combination Primary Classification (Both Tracks Preserve ALL Raw Multi-Flags & Single Subtraction!)
| `(identity_path_within_56, composition_path_within_56)` | Track 1 Primary (`N_clean_strict`, unbounded gaps active) | Track 2 Primary (`N_ledger56_desc`, declared 56-ID scope) |
|---|---|---|
| `(HIT, HIT)`, `(HIT, UNKNOWN)`, `(HIT, RULED_OUT)` (3 combos) | **`1. EXPOSED_DIRECT_ID_OR_ALIAS`** *(unbounded gaps NEVER overwrite known hit!)* | **`1. EXPOSED_DIRECT_ID_OR_ALIAS`** |
| `(UNKNOWN, HIT)`, `(RULED_OUT, HIT)` (2 combos) | **`2. EXPOSED_EXACT_COMPOSITION_DERIVED`** *(unbounded gaps NEVER overwrite known hit!)* | **`2. EXPOSED_EXACT_COMPOSITION_DERIVED`** |
| `(UNKNOWN, UNKNOWN)`, `(UNKNOWN, RULED_OUT)`, `(RULED_OUT, UNKNOWN)` (3 combos) | **`3. ISOLATED_EXPOSURE_UNKNOWN`** | **`3. ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER56`** *(explicitly covers identity-UNKNOWN + composition-RULED_OUT!)* |
| `(RULED_OUT, RULED_OUT)` (1 combo) | **`3. ISOLATED_EXPOSURE_UNKNOWN`** *(if any unbounded/out-of-scope gap applies)*; else **`4. NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER`** | **`4. NOT_DETECTED_IN_AUDITED_56ID_LEDGER`** *(ONLY when BOTH paths are ruled out across ALL 56 audited entries within declared scope!)* |

- **Gate 2 Historical Family Overlap Dual Disclosure**: In Gate 2, `historical_family_overlap` explicitly records TWO separate fields for every enrolled candidate:
  1. `historical_family_overlap_within_56 ∈ {TRUE, FALSE, UNKNOWN}` (evaluated against the 56 audited entries via frozen Rfam/sequence criteria);
  2. `historical_family_overlap_out_of_scope = "UNKNOWN"` (explicitly reflecting unprojected/unbounded out-of-scope history — NEVER collapsed into `FALSE`!).

---

## 5. Information-Access Boundary, Minimal Field Scope & Four-Timestamp Separation (Closing Codex #2 §126 Item 3)

1. **Minimal Public Field Scope for 56-ID Enrichment**:
   - The 56-ID GraphQL enrichment requests ONLY `pdbx_database_PDB_obs_spr { id pdb_id replace_pdb_id }` and `entity_poly { type pdbx_seq_one_letter_code_can }` (dropping raw `pdbx_seq_one_letter_code` as unnecessary under the locked §3.1 canonical equivalence definition!).
2. **Explicit Information-Access & Persistence Boundary**:
   - Reading public `pdbx_seq_one_letter_code_can` to compute `canonical_seq_sha256` **IS accessing public sequence source information** — it MUST NEVER be described as "sequences were not accessed", "fully anonymous", or "externally verified zero-disk-write".
   - The script's in-memory hashing and non-emission of raw sequence strings to output JSON/logs is strictly a **written scope and local implementation contract** (subject to offline code/mock audit), NOT an external proof of host-wide persistence history.
3. **Strict Four-Timestamp Separation & Zero Count-Conditioned Revision**:
   - Every downstream report separates four distinct UTC timestamps:
     1. `original_ledger_097b3dce_utc` (offline 15/16-source ID projection);
     2. `exposed56_enrichment_supplement_utc` (separate dated 56-ID public metadata supplement);
     3. `first_full_window_query_utc` (first moment any full-window candidate becomes visible);
     4. `subsequent_errata_utc` (if any future non-data-driven correction ever occurs).
   - **No post-hoc scope, rule, or track modification may EVER be conditioned on observed window or enrollment counts.**
