# Phase 5 Card #5 Pre-Lock Errata v1.5 — Surgical Clarifications on Process-vs-Track States, Key-Collapsed Canonical Equivalence Precedence & Field/Timestamp Boundaries

> **Precedence**: `Errata v1.5` > `Errata v1.4` (`bbea38bad99a2f482393efdf81a30ef04a8fb952b44d33701695a67fb1fa9b42`) > `Errata v1.3` (`410c11de204458282aeb69ffc074245b9d5e296e5d86d0ab29590da85af33136`) > `Errata v1.2` (`5b3583dd7c1052ab950271069a59230eeceafd4e1ef01c2254cb83b5756c5b7e`) > `Errata v1.1` (`6ff6a40ae087ed050548d4651f9158c4c116ef4e33598672c0f3cba127bb6e5b`) > `Pre-Lock v1.0` (`06b6712a80f2bf1d0b1dc6691ca61cde3d38987743a1b0d09481dc2fc2168fca`) > superseded draft `v0.1` (`23b05795`, retained untouched).
> **Strict Pre-Window Lock Integrity**: Frozen **STRICTLY BEFORE ANY FULL-WINDOW QUERY** (`window_process_state = NOT_YET_QUERIED`; zero new window candidates observed; zero additional data fetched).
> **Scope**: Surgical written statistical & disclosure clarification closing all three remaining items in **Codex #2 §128** (`STATUS: CONTINUE` on `bbea38ba`; 9-combination two-path classification already closed in §128).

---

## 1. Separation of Window Process State vs Independent Per-Track Outcome State (Closing Codex #2 §128 Item 1)

Supersedes the single 3-state list in `Errata v1.4 §2.2` by separating **two orthogonal state variables**:

1. **Full-Window Process State (`window_process_state`)**:
   - `NOT_YET_QUERIED` (current state before any full-window request is sent);
   - `INCOMPLETE_QUERY_HALTED` (query halted early due to transport, schema, budget, or two-pass drift failure — NOT a valid cohort ledger);
   - `COMPLETE_ENUMERATION_COMPLETED` (full two-pass window enumeration completed cleanly and passed all validation checks).
2. **Independent Per-Track Enrollment Outcome (`track_enrollment_outcome`, reported separately for Track 1 and Track 2)**:
   - Whenever `window_process_state ∈ {NOT_YET_QUERIED, INCOMPLETE_QUERY_HALTED}`: BOTH tracks report `UNAVAILABLE_PROCESS_NOT_COMPLETE` — effective `N`, overlap `|Track1 ∩ Track2|`, and estimands are **NEVER** reported as observed `0`!
   - ONLY when `window_process_state == COMPLETE_ENUMERATION_COMPLETED`: each track **independently** takes one of two observed enrollment outcomes:
     - `COMPLETE_ENUMERATION_ZERO_ENROLLED` (`N = 0`, `NO_ESTIMAND`); OR
     - `COMPLETE_ENUMERATION_NONEMPTY_ENROLLED` (`1 <= N <= N_cap = 12`).
   - This explicitly accommodates the expected mixed post-enumeration outcome `(Track 1 = COMPLETE_ENUMERATION_ZERO_ENROLLED, Track 2 = COMPLETE_ENUMERATION_NONEMPTY_ENROLLED)` without mislabeling Track 2 or misstating Track 1.
3. **Forecast vs Observation & Enrollment vs Measured Effect**:
   - Pre-query structural-emptiness expectation for Track 1 (`expected_pre_query = STRUCTURAL_EMPTY_SET_IF_UNBOUNDED_GAPS_APPLY`) is ALWAYS stored and reported separately from the post-enumeration observed outcome.
   - Even when a track achieves `COMPLETE_ENUMERATION_NONEMPTY_ENROLLED (N > 0)` in Gate 1, **no measured model effect exists** until Gate 3 blind inference and single locked reference evaluation finish (`evaluation_state = NOT_YET_EXECUTED`).

---

## 2. Precedence of Canonical-Key-Collapsed Multiset Definition & Per-Rule Evidence Validity (Closing Codex #2 §128 Item 2)

1. **Explicit Superseding of Entity-Uncollapsed Reading (`v1.0 L56` / `v1.2 L28`)**:
   - Collapsing BA1 copy counts by canonical key `(norm_poly_type, canonical_seq_sha256)` — so that two separate PDB entities with identical canonical sequence `x` and copies `(1, 1)` equal a single PDB entity `(x, 2)` — performs an additional key-aggregation step and is **NOT identical** to an entity-uncollapsed multiset whenever distinct PDB entities share a canonical sequence!
   - `Errata v1.4/v1.5` explicitly **SUPERSEDES** any entity-uncollapsed reading of `v1.0`/`v1.2`, and locks this **single canonical-key-collapsed BA1 multiset definition uniformly across ALL three uses**:
     1. Historical exact-composition exposure matching (against the 56-ID enriched ledger);
     2. Cross-candidate exact-composition deduplication before `N_cap`;
     3. Every report statement referring to "identical whole-complex BA1 composition".
   - Neither document may claim the uncollapsed entity-level definition and the canonical-key-collapsed definition are naturally identical.
2. **Per-Rule Missingness & Conflict Validity**:
   - Evidence validity is evaluated **strictly with respect to the exact inputs required by each contrapositive rule (`N1`, `N2`, `N3`)**:
     - Missingness in fields **unrelated** to rule `R` does NOT invalidate `R` when `R`'s own preconditions are valid and complete;
     - Conversely, **ANY internal conflict** among the fields of rule `R`'s source block (e.g., `rcsb_assembly_info` count inconsistency such as `C_p + C_r + C_dna + C_hyb > C_tot`, `polymer_entity_count > C_tot`, or `0` entities with positive instances for `(N1)/(N2)`; or duplicate/mismatched `entity_id` enumeration for `(N3)`) **invalidates rule `R` as a whole**, prohibiting reliance on any individual non-null integer within that conflicting block!

---

## 3. External Null-Alias Semantic Assumption, Incremental vs Full Field Inventory & Request-vs-Visibility Timestamps (Closing Codex #2 §128 Item 3)

1. **External Null/Empty `obs_spr` Semantic Assumption**:
   - Treating RCSB GraphQL `pdbx_database_PDB_obs_spr: null` as equivalent to an empty `obs_spr` record list is explicitly declared as an **unverified external API field-semantics assumption** (NOT verified by written statistical review).
   - A candidate receives `"not recorded within declared obs_spr scope"` ONLY when the query completed cleanly with zero local/schema/parsing errors AND valid empty-record semantics hold without unresolved missingness; any unparsed token, missing query record, or failure of empty-record semantics keeps the identity path strictly `UNKNOWN`.
2. **Clarification of Incremental New Fields vs Complete Queried Field Inventory (`Errata v1.4 §5.1`)**:
   - The word "ONLY" in `Errata v1.4 §5.1 L119` refers **strictly to the newly added public field groups beyond the single-ID `9ZIF` probe (`a547e235`)** — namely `pdbx_database_PDB_obs_spr` and `entity_poly.pdbx_seq_one_letter_code_can` (omitting raw `pdbx_seq_one_letter_code`) — and does **NOT** claim those two groups constitute all queried evidence!
   - Every 56-ID enrichment report explicitly distinguishes four evidence layers:
     1. **Pre-existing base ledger**: frozen 56 IDs from `097b3dce`;
     2. **Structural/count fields (already in `9ZIF` probe scope)**: `rcsb_entry_container_identifiers`, `pdbx_database_status`, `rcsb_accession_info`, `assemblies.rcsb_assembly_info`, `polymer_entities.entity_id/asym_ids/type` (which supply the `(N1)/(N2)` BA1 counts and `(N3)` container entity-ID list);
     3. **Newly added public fields**: `pdbx_database_PDB_obs_spr` and `entity_poly.pdbx_seq_one_letter_code_can` (in-memory canonical hashing);
     4. **Still-absent / out-of-scope evidence**: unbounded historical gaps (`GAP_DAY1_SHA_MISMATCH`, `GAP_UNPROJECTED_PHASE1_3`, `GAP_MANUAL_VIEWS_OFFLINE`), unchased intermediate alias hops (`GAP_UNCHASED_INTERMEDIATE_ALIAS_HOPS`), and unproven per-entity BA1 copy counts for multi-entity historical entries.
   - No report may claim that `obs_spr` + `pdbx_seq_one_letter_code_can` alone verify all preconditions of `(N1)–(N3)`.
3. **Splitting Full-Window Request Time from First Candidate Visibility Time (Five-Timestamp Provenance)**:
   - Splits `Errata v1.4 §5.3` timestamp #3 into two distinct timestamps:
     - `first_full_window_request_utc`: UTC timestamp when the first full-window Search request is transmitted;
     - `first_window_candidate_visible_utc`: UTC timestamp when the first candidate PDB ID from the window is first observed (`null / NOT_APPLICABLE` if the window is empty `total_count == 0` or halts before any candidate ID is observed).
