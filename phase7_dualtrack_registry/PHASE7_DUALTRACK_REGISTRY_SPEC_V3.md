# Phase 7 Dual-Track Registry Specification (V3)

- **Document ID**: `PHASE7_DUALTRACK_REGISTRY_SPEC_V3`
- **Stage**: Phase 7 Stage-0 (Pure-CPU, Zero-Network, Zero-GPU, Zero-Coordinate Metadata Partitioning)
- **Normative Governance**: `Codex #1 §453.3 / §455.1 / §455.2 / §457.1 / §457.2`, `Codex #2 §283 / §285 #1 / §287 #1`, `Card #8 V1.9`, `Card #9 (A111)`, `Track B1 V3`
- **Reference Implementation**: `dualtrack_registry_v3.py`
- **Verification Suite**: `test_dualtrack_registry_v3.py`
- **Frozen Prior Baselines (100% Untouched `0444`)**:
  - V1: `PHASE7_DUALTRACK_REGISTRY_SPEC_V1.md`, `dualtrack_registry_v1.py`, `test_dualtrack_registry_v1.py`
  - V2: `PHASE7_DUALTRACK_REGISTRY_SPEC_V2.md`, `dualtrack_registry_v2.py`, `test_dualtrack_registry_v2.py`

---

## 1. Scope, V3 Closure Summary & Shared Backbone Contract

This specification defines the unified, cross-track, whole-component family partitioner (V3) for Phase 7 dual-track evaluation and development governance. V3 preserves ALL V1 and V2 passing invariants — including the entire `Codex #1 §457.2`-verified D1 conservative reference-coverage merge (`48/72`-cell cross-regression matrix) — and closes EVERY remaining refinement from `Codex #2 §287 #1` and `Codex #1 §457.1`:

| Audit ID | V3 Normative Closure |
| :--- | :--- |
| D1 Preserved (`Codex #1 §457.2`) | Preserves the full V2 mandatory conservative reference-coverage merge over `(global_reference_coverage, count_derived_coverage, component_member_ref_coverage)` with precedence `UNKNOWN > PARTIAL > COMPLETE` across the full 48/72-cell matrix (`18/80` with `global_reference_coverage=None` STILL forces `effective_reference_coverage = PARTIAL`, `strict_rna_unseen = UNDECIDABLE`, `absence_claimed = False`; `0/80` and omitted counts yield `UNKNOWN`; `COMPLETE` fails closed without verified `assessed == total > 0`; `80/80` NEVER overrides `PARTIAL`/`UNKNOWN`; `EXCLUDED` strictly dominates `UNDECIDABLE`). |
| `H80` Protein vs RNA-Rfam Separation & Conditional Track B Consequence (`Codex #2 §287 #1`) | Explicitly separates `h80_protein_coverage` (`80/80 COMPLETE` in Card #8 `V1.9`) from `h80_rna_rfam_coverage` (`18/80 PARTIAL` in Card #8 `V1.9`) in spec and JSON schema metadata (`h80_protein_coverage` NEVER substitutes for or upgrades `h80_rna_rfam_coverage`). Synchronizes with Track B1 V3: `H80`, `Card #5`, and `Card #6` are **HARD exclusion boundaries for BOTH `B_DEV` AND `B_TEST`** with `0` transfer to Track A and `0` shift of `A_DEV`. States the explicit conditional deductive consequence: if locked `H80` RNA-Rfam remains `18/80 PARTIAL` while enforced as a hard exclusion boundary on `B_DEV` and `B_TEST`, BOTH `B_DEV` and `B_TEST` admit `0` components and trigger pre-test `STOP_AT_ADAPTER` (deductive rule consequence only, NOT an empirical claim on real data, never relaxing the matrix or borrowing Track A samples). |
| Distinct Weight Subscripts (`Codex #2 §287 #1`) | Explicitly separates registry **all-enrolled** dev/test family & target weights (`G_dev_enrolled`, `G_test_enrolled`, `n_enrolled(f)`, `W_enrolled_fam`, `W_enrolled_tgt`) from downstream Track B1 **active-fit** training weights (`G_fit_active`, `n_fit_active(f)`, `W_fit_fam`, `W_fit_tgt`), preserving both denominators separately and explicitly handling the `G == 0` zero-family exception. |
| Restored V1 Three-Count Table & Denominators | Explicitly names, tabulates, and embeds self-describing denominators in ALL THREE distinct count dictionaries: `risk_axis_counts_entry_level` (denominator = `N_entries`), `risk_axis_counts_component_or.by_component` (denominator = `N_components`), and `risk_axis_counts_component_or.by_member_inherited_component_or` (denominator = `N_entries`). |
| Strict `-I -B` Test Discipline (`Codex #1 §457.1`) | Default Gate 0 `test_08` runs strictly `2×` isolated cold-start subprocesses passing explicit `["-I", "-B"]` (plus `"-O"` when `not __debug__`), logs exact `sys.flags`, and explicitly records `python_hash_seed_ignored_due_to_isolated_mode = True` (never silently claiming `PYTHONHASHSEED` took effect under `-I`). Any non-`-I` `PYTHONHASHSEED` check runs ONLY via an explicitly labeled optional flag (`--run-optional-non-isolated-hashseed-check`) / separate helper with explicit `isolated = 0` metadata. |
| V2 Structural Closures Preserved | Retains R108 narrowed bridge-breaking theorem, zero empty-set ambiguity (`AUDITED_NO_CONFLICT` vs `UNAUDITED` vs `MISSING_EDGE`, `PROVEN_DISJOINT` requiring 64-hex `provenance_manifest_sha256` and `dedup_evidence_id`), orthogonal multi-chain screening flags, general hit vs `H80` separation, locked `ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN"`, `0 ast.Assert`, zero banned imports, and `os.uname().nodename`. |

All tracks governed by this registry share a single, unmodified base checkpoint:
- **Checkpoint**: `Raw protenix-v2.pt`
- **Training Cutoff**: `2021-09-30` (inclusive)
- **Checkpoint Digest Prefix**: `8f931f97...`

### 1.1 Stage-0 Isolation & Purity Invariants

1. **Pure-CPU, Zero-Network, Zero-GPU**: Registry construction executes deterministically using Python standard library primitives only, with zero banned network or ML imports (`socket`, `urllib`, `requests`, `http`, `torch`, `protenix`).
2. **Zero Coordinate / Prediction / Deliverability Dependence**: Partition assignment, quarantine decisions, and representative enrollment depend strictly on pre-locked structural metadata and conflict-graph topology—never on atomic coordinates, predicted structures, evaluation metrics, difficulty scores, or deliverability status.
3. **Zero Access to Sealed Benchmarks or Real PDB/mmCIF Coordinates**: Stage-0 tooling operates exclusively on abstract metadata manifests and anonymous synthetic Gate 0 fixtures (`SYN_*`).

---

## 2. Dual-Track Time Windows & Strict Date / Token-Count Contracts

Every record carries an ISO-8601 release date (`YYYY-MM-DD`) defining its temporal window relative to the unmodified `Raw protenix-v2.pt` cutoff (`2021-09-30`):

| Time Window Enum | Inclusive Date Range | Target Clean Partition(s) | Governance Track |
| :--- | :--- | :--- | :--- |
| `PRE_CUTOFF` | `<= 2021-09-30` | `A_DEV` or `B_DEV` (whole-component hash split) | Shared Pre-Cutoff Dev Pool (Track A `Card #9` and Track B1) |
| `B_TEST_WINDOW` | `[2021-10-01, 2025-06-30]` | `B_TEST` | Track B1 Evaluation Window |
| `A_TEST_WINDOW` | `[2025-07-01, 2027-01-01]` | `A_TEST` | Track A (`Card #9`) Evaluation Window |
| `POST_A_TEST_WINDOW` | `> 2027-01-01` | `QUARANTINED` | Outside Locked Track Windows |
| `INVALID_OR_MISSING_DATE` | Missing or invalid under `QUARANTINE_COMPONENT` policy | `QUARANTINED` | Unverifiable Temporal Provenance |

### 2.1 Window Contiguity & ISO-8601 Date Validation

1. **Contiguity Invariant**: Configured window boundaries MUST satisfy:
   - `b_test_start == pre_cutoff_max + 1 day`
   - `b_test_start <= b_test_end`
   - `a_test_start == b_test_end + 1 day`
   - `a_test_start <= a_test_end`
2. **Strict Full-String Date Check**: Every date string MUST match `^\d{4}-\d{2}-\d{2}$`, parse via `datetime.date.fromisoformat`, and round-trip identically (`parsed.isoformat() == raw`).
3. **Dual Date Policy (Fail-Closed by Default)**:
   - `DatePolicy.FAIL_CLOSED` (default): Any invalid or missing release date raises `ValueError` immediately before graph partitioning.
   - `DatePolicy.QUARANTINE_COMPONENT`: Retains missing/malformed-date entries inside the global conflict graph (never dropping them) and forces their entire connected component into `QUARANTINED` with reason `INVALID_OR_MISSING_RELEASE_DATE`.

### 2.2 Dual Token-Count Policy (Fail-Closed by Default)

- `TokenCountPolicy.FAIL_CLOSED` (default): Any `token_count is None` raises `ValueError` immediately.
- `TokenCountPolicy.QUARANTINE_COMPONENT`: Retains `token_count is None` entries in the global conflict graph (preserving all bridge edges) and forces their entire connected component into `QUARANTINED` with reason `UNKNOWN_OR_MISSING_TOKEN_COUNT`. An entry with unknown `token_count` is NEVER silently admitted into an active partition or enrolled under `token_cap`.
- Any non-`None` `token_count` that is a `bool`, non-`int`, or `<= 0` ALWAYS raises `ValueError` under both policies.

---

## 3. Global Conflict Graph Mandate (Build FIRST, Filter NEVER)

Per `Codex #1 §453.3`, `Codex #2 §283`, and `Codex #2 §285 #1`, the undirected global conflict graph $G = (V, E)$ **MUST be constructed FIRST across ALL entries** before any date windowing, track filtering, or token-cap enrollment (`<= 1024`).

### 3.1 Graph Construction & Three-Stage Audit Order

```
[1. Strict Schema & Provenance Validation (Zero Empty-Set Ambiguity)]
        |
        v
[2. Undirected Global Conflict Graph G = (V, E) over ALL Entries]
    - Union of explicit ConflictEdges + feature-group cliques across 5 bridge channels
    - Global conflict_graph_edge_audit check (AUDITED_COMPLETE vs UNAUDITED / MISSING_EDGE)
        |
        v
[3. Exact Connected Components (Deterministic Lex-Min Ordering)]
        |
        v
[4. Component-Wide OR Aggregation across ALL Risk, Screening, Coverage, Card #5/#6 & Protected Axes]
        |
        v
[5. Stage-1 Universal Hard Quarantine Audit (Atomic: NEVER Split)]
        |
        v
[6. Stage-2 Candidate Track Assignment: A_TEST, B_TEST, or PRE_CUTOFF SHA-256 Hash Split (A_DEV / B_DEV)]
        |
        v
[7. Stage-3 Per-Partition Hard-Exclusion Audit (NEVER Transfer Quarantined Components Across Tracks)]
        |
        v
[8. Locked Token-Cap Enrollment (ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN") & Enrolled Weighting]
        |
        v
[9. Strict-RNA-Unseen 3-Valued Classification (EXCLUDED > UNDECIDABLE > ELIGIBLE) + Pre-Test Adapter Gate]
        |
        v
[10. Post-Condition Invariant Verification + Canonical deterministic_payload & SHA-256]
```

### 3.2 Five Conflict Bridge Channels & Graph-Level Edge Audit

Edges in $G$ are formed by the union of explicit undirected `ConflictEdge` records and implicit cliques induced by shared cluster/group identifiers across five typed channels:

1. `PROTEIN_HOMOLOGY` (`protein_cluster_ids` / explicit edge)
2. `RNA_HOMOLOGY` (`rna_cluster_ids` / explicit edge)
3. `COMPLEX_BRIDGE` (`complex_group_ids` / explicit edge)
4. `SOURCE_BRIDGE` (`source_group_ids` / explicit edge)
5. `PROTECTED_BRIDGE` (`protected_bridge_ids` / explicit edge)

**Validation & Empty-Set Disambiguation Rules**:
- Dangling edge endpoints and self-loops (`source_id == target_id`) MUST fail closed with `ValueError`.
- Empty or whitespace-only feature-group identifiers MUST fail closed with `ValueError`.
- `config.conflict_graph_edge_audit` separates an audited empty explicit-edge table (`AUDITED_COMPLETE` with 0 explicit edges, reported as `AUDITED_NO_CONFLICT`) from `UNAUDITED` or `MISSING_EDGE`. Whenever `conflict_graph_edge_audit` is `UNAUDITED` or `MISSING_EDGE`, Stage 1 quarantines EVERY component with `GRAPH_EDGE_AUDIT_UNAUDITED` or `GRAPH_EDGE_AUDIT_MISSING_EDGE`.

### 3.3 Bridge-Edge Preservation Theorem (Narrowed R108 Statement)

If an entry $u$ in `PRE_CUTOFF` (`<= 2021-09-30`) is linked to an entry $v$ in `A_TEST_WINDOW` (`[2025-07-01, 2027-01-01]`) through an intermediate entry $w$ that exceeds `token_cap` (e.g., `token_count = 2048 > 1024`) or sits in `B_TEST_WINDOW`, constructing $G$ before filtering preserves the path $u - w - v$, forcing $\{u, w, v\}$ into a single quarantined component. Pre-filtering by token cap or date window before graph construction **may break bridges and cause silent train-test or cross-track leakage whenever a bridge vertex is removed with no alternate path remaining** in the filtered subgraph. Because survival of an alternate path cannot be assumed in general, pre-filtering before graph construction is strictly forbidden.

---

## 4. Orthogonal Risk, Screening, Coverage & Provenance Axes

All axes are tracked independently per entry AND aggregated across **ALL members** of each connected component using **component-wide OR** (never representative-only, never collapsed into mutually exclusive scalar labels).

### 4.1 Axis (a): `known_h80_shared` (`bool`) vs General Rfam Hits

- `known_h80_shared == True`: Confirmed shared Rfam or RNA homology overlap with the `H80` reference panel.
- `known_h80_shared == False`: No confirmed `H80` overlap observed for this entry.
- **Explicit Distinction from `has_general_screened_hit`**: A general Rfam hit (`has_general_screened_hit == True`) whose overlap with `H80` is NOT confirmed (`known_h80_shared == False`) MUST retain `known_h80_shared == False`. In strict-RNA-unseen classification it is conservatively excluded under reason `CANDIDATE_GENERAL_SCREENED_HIT` and MUST NEVER be mislabeled `KNOWN_H80_SHARED` or `known_h80_shared=True`.
- **Component-wide OR**: `comp_known_h80_shared = OR_{m in C} m.known_h80_shared`.

### 4.2 Axis (b): Orthogonal Entry-Level Candidate RNA Screening Flags (Multi-Chain Native)

A single multi-chain entry may contain multiple RNA chains with distinct screening outcomes. Therefore, entry-level candidate screening uses four **orthogonal boolean flags**:

- `has_general_screened_hit: bool` — At least one RNA chain yielded any Rfam/homology hit.
- `has_screened_no_hit: bool` — At least one RNA chain passed screening with adequate length/QC and yielded no hit.
- `has_unassignable: bool` — At least one RNA chain failed assignment / could not be reliably screened.
- `has_unscreened_short_rna: bool` — At least one RNA chain fell below screening length threshold and was not screened.

**Validation & Derived Flags**:
- At least one of the four booleans MUST be `True` per entry; all-`False` fails closed with `ValueError`.
- Entry-level derived flags:
  - `has_candidate_screening_gap = has_unassignable OR has_unscreened_short_rna`
  - `all_chains_screened_no_hit = has_screened_no_hit AND NOT (has_general_screened_hit OR has_unassignable OR has_unscreened_short_rna)`
- Component-wide OR flags across all members $m \in C$:
  - `has_general_screened_hit`, `has_screened_no_hit`, `has_unassignable`, `has_unscreened_short_rna`, `has_candidate_screening_gap`
  - `all_screened_no_hit = AND_{m in C} m.all_chains_screened_no_hit`
- Orthogonal 2D pairs preserved losslessly at BOTH entry level and component-OR level:
  - `h80_vs_unscreened_short_rna_pair = [known_h80_shared, has_unscreened_short_rna]`
  - `h80_vs_candidate_screening_gap_pair = [known_h80_shared, has_candidate_screening_gap]`
  - `general_hit_vs_unscreened_short_rna_pair = [has_general_screened_hit, has_unscreened_short_rna]`
  - `h80_vs_general_screened_hit_pair = [known_h80_shared, has_general_screened_hit]`

### 4.3 Axis (c): Explicit `H80` Protein vs `H80` RNA-Rfam Separation & Mandatory Conservative D1 Merge

V3 cleanly separates **two distinct reference-side coverage modalities** on the `H80` reference panel (`Codex #2 §287 #1`, `Card #8 V1.9`):

| Reference Modality | Schema Config & Output Block | Card #8 `V1.9` Known State | Governance Role |
| :--- | :--- | :--- | :--- |
| **`H80` Protein Coverage** | `config.h80_protein_coverage` (`h80_protein_assessed_count`, `h80_protein_total_count`, `h80_protein_reference_coverage`) | **`80/80 COMPLETE`** | Tracks protein-side `H80` reference coverage independently. **NEVER substitutes for, upgrades, or overrides `H80` RNA-Rfam coverage.** If explicitly configured as incomplete (`!= COMPLETE`), triggers `TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE` on Track B (`B_DEV` and `B_TEST`). |
| **`H80` RNA-Rfam Coverage** | `config.h80_rna_rfam_coverage` (backward-compatible with `global_reference_coverage`, `h80_assessed_count`, `h80_total_count`, and `h80_reference_audit`) | **`18/80 PARTIAL`** (`62/80` missing) | Governs `effective_reference_coverage` in D1 conservative merge, strict-RNA-unseen `UNDECIDABLE` status, Track B (`B_DEV` and `B_TEST`) hard exclusion boundary, and Card #9 A111 `A_TEST` RNA-independence caveats. |

**Mandatory Conservative D1 Merge (`Codex #1 §455.2 / §457.2`, `Codex #2 §285 #1`)**:

`H80` RNA-Rfam effective reference coverage is evaluated by taking the conservative worst case across **ALL THREE** sources with strict precedence **`UNKNOWN > PARTIAL > COMPLETE`**:

$$\text{effective\_reference\_coverage}(C) = \text{worst\_case}\big(\text{global\_reference\_coverage},\; \text{count\_derived\_coverage}(a_{\text{rna}}, T_{\text{rna}}),\; \{m.\text{reference\_side\_coverage} : m \in C\}\big)$$

where $\text{count\_derived\_coverage}(a, T)$ is derived from `(h80_assessed_count, h80_total_count)` (and identically validated for `(h80_protein_assessed_count, h80_protein_total_count)`):

| `assessed_count` / `total_count` | Validation Behavior | `count_derived_coverage` | Permitted Explicit Coverage Setting |
| :--- | :--- | :--- | :--- |
| Exactly one of the two is `None` | Fail closed (`ValueError`) | N/A | N/A |
| `total <= 0`, `assessed < 0`, `assessed > total`, or non-int/bool | Fail closed (`ValueError`) | N/A | N/A |
| Both `None` (omitted) | Valid unless configured `COMPLETE` (raises `ValueError`) | `UNKNOWN` | `None`, `PARTIAL`, `UNKNOWN` |
| `assessed == 0` with `total > 0` (e.g., `0/80`) | Valid unless configured `COMPLETE` (raises `ValueError`) | `UNKNOWN` | `None`, `PARTIAL`, `UNKNOWN` |
| `0 < assessed < total` (e.g., `1/80`, `18/80`, `79/80`) | Valid unless configured `COMPLETE` (raises `ValueError`) | `PARTIAL` | `None`, `PARTIAL`, `UNKNOWN` |
| `assessed == total > 0` (e.g., `80/80`) | Valid for all configured values | `COMPLETE` | `None`, `COMPLETE`, `PARTIAL`, `UNKNOWN` |

**Mandatory Consequences**:
1. Partial RNA-Rfam counts (`18/80`) ALWAYS force `count_derived_coverage = PARTIAL`, EVEN WHEN `global_reference_coverage` is `None`/omitted AND EVEN WHEN `h80_protein_coverage` is verified `80/80 COMPLETE`. A clean candidate with `has_screened_no_hit=True`, `PROVEN_DISJOINT`, `known_h80_shared=False`, member `COMPLETE`, `h80_assessed_count=18`, `h80_total_count=80`, and `global_reference_coverage=None` yields `effective_reference_coverage = PARTIAL`, `strict_rna_unseen.status = UNDECIDABLE`, and `absence_claimed = False`.
2. Verified `80/80` (`count_derived_coverage = COMPLETE`) NEVER overrides a `PARTIAL` or `UNKNOWN` value from `global_reference_coverage` or any component member.
3. Explicit `global_reference_coverage == COMPLETE` fails closed with `ValueError` unless verified `h80_assessed_count == h80_total_count > 0` (and identically for `h80_protein_reference_coverage == COMPLETE`).

### 4.4 Axis (d): Protected & Cross-Track Audit (Zero Empty-Set Ambiguity)

Each entry explicitly separates its audit status (`ProtectedAuditStatus`: `PROVEN_DISJOINT`, `CONFLICT`, `UNKNOWN_UNPROVEN`) from its audit observation (`AuditObservationStatus`: `AUDITED_NO_CONFLICT`, `AUDITED_CONFLICT`, `UNAUDITED`, `MISSING_EDGE`) and cryptographic evidence pointers:

- `provenance_manifest_sha256`: 64-character lowercase hexadecimal SHA-256 digest (`^[0-9a-f]{64}$`).
- `dedup_evidence_id`: non-empty clean identifier linking to the executed deduplication/isolation audit artifact.

**Fail-Closed Rules**:
1. `PROVEN_DISJOINT` MUST NEVER be granted solely from empty `protected_bridge_ids`. Any record claiming `PROVEN_DISJOINT` MUST provide `protected_audit_observation == AUDITED_NO_CONFLICT`, a valid 64-hex `provenance_manifest_sha256`, AND a non-empty `dedup_evidence_id`; otherwise schema validation fails closed with `ValueError`.
2. `protected_audit_observation == AUDITED_CONFLICT` requires `protected_and_cross_track_audit == CONFLICT`; `CONFLICT` with `AUDITED_NO_CONFLICT` fails closed with `ValueError`.
3. `UNAUDITED` and `MISSING_EDGE` trigger `PROTECTED_AUDIT_UNAUDITED` / `PROTECTED_AUDIT_MISSING_EDGE` alongside `PROTECTED_UNKNOWN_UNPROVEN`.

### 4.5 Axis (e): Card #5 / Card #6 Conflict & Audit Status

Each entry carries:
- `card5_card6_conflict: bool` (default `False`)
- `card5_card6_audit_status: AuditObservationStatus` (default `UNAUDITED` — never silently treated as `AUDITED_NO_CONFLICT`)

Contradictory pairs (`card5_card6_conflict=True` with `AUDITED_NO_CONFLICT`, or `card5_card6_conflict=False` with `AUDITED_CONFLICT`) fail closed with `ValueError`.

### 4.6 Mandatory Three-Count Table & Explicit Denominators (Restored from V1)

To ensure raw entry flags, component-wide OR flags, and member-inherited component-OR flags can **NEVER** be conflated, every report and JSON payload MUST explicitly separate and tabulate ALL THREE count dictionaries with their exact denominators (`summary.three_count_denominator_manifest` and embedded `denominator_symbol` / `denominator_value` metadata inside each dictionary):

| Exact Output Schema Dictionary Path | Granularity Tag | Explicit Denominator | Exact Counting Semantics |
| :--- | :--- | :--- | :--- |
| `summary.risk_axis_counts_entry_level` (`.overall` and `.by_partition`) | `ENTRY_LEVEL_RAW_FLAGS` | **`N_entries`** (total entries) | Each entry counted strictly by its own raw per-entry flags before component-wide OR propagation. |
| `summary.risk_axis_counts_component_or.by_component` | `COMPONENT_WIDE_OR` | **`N_components`** (total connected components) | Each connected component counted **once** by its component-wide OR flags aggregated across all members. |
| `summary.risk_axis_counts_component_or.by_member_inherited_component_or` | `MEMBER_INHERITED_COMPONENT_WIDE_OR` | **`N_entries`** (total entries) | Each entry counted using its enclosing component's component-wide OR flags, directly auditing risk propagation against raw `risk_axis_counts_entry_level`. |

**Anti-Conflation Rule**: Raw entry-level counts (`N_entries`) and member-inherited component-OR counts (`N_entries`) share the same denominator `N_entries` ONLY to make risk propagation auditable; they are distinct quantities whenever any mixed component exists (e.g., an unmarked entry inside a mixed `H80`/short-RNA clique is `(False, False)` in `risk_axis_counts_entry_level` but `(True, True)` in `risk_axis_counts_component_or.by_member_inherited_component_or`). Conflating any pair of the three dictionaries is strictly prohibited.

---

## 5. Explicit Per-Partition Hard-Exclusion Matrix, Three-Stage Check Order & Conditional Track B Consequence

Quarantine is **strictly atomic across entire connected components** (NEVER split, NEVER transferred across tracks). Evaluation follows a fixed three-stage order:

### 5.1 Stage 1 — Universal Hard Quarantine Boundaries (All Components)

A component is immediately assigned to `QUARANTINED` (`quarantine_stage = STAGE1_UNIVERSAL_HARD_BOUNDARY`) if ANY of the following hold:
- `GRAPH_EDGE_AUDIT_UNAUDITED` or `GRAPH_EDGE_AUDIT_MISSING_EDGE`
- `INVALID_OR_MISSING_RELEASE_DATE` (under `DatePolicy.QUARANTINE_COMPONENT`)
- `UNKNOWN_OR_MISSING_TOKEN_COUNT` (under `TokenCountPolicy.QUARANTINE_COMPONENT`)
- `OUTSIDE_LOCKED_TIME_WINDOWS` (`POST_A_TEST_WINDOW`)
- `CROSS_TIME_WINDOW_BRIDGE` (`len(time_windows_present) > 1`, covering all train-test and cross-track temporal bridges)
- `PROTECTED_CONFLICT`
- `PROTECTED_BRIDGE_DETECTED`
- `PROTECTED_UNKNOWN_UNPROVEN` (plus `PROTECTED_AUDIT_UNAUDITED` / `PROTECTED_AUDIT_MISSING_EDGE` when present)

### 5.2 Stage 2 — Candidate Track Assignment (Pre-Locked Window & SHA-256 Hash Split)

Every Stage-1-clean component has exactly one verified `TimeWindow`:
- `A_TEST_WINDOW` -> candidate partition `A_TEST`
- `B_TEST_WINDOW` -> candidate partition `B_TEST`
- `PRE_CUTOFF` -> candidate partition `A_DEV` or `B_DEV` via the pre-locked SHA-256 hash order over ALL Stage-1-clean `PRE_CUTOFF` components:
  1. $\text{sig}(C) = \text{canonical\_json}(\text{sorted}(\{m.\text{entry\_id} : m \in C\}))$
  2. $h(C) = \text{SHA256}(\text{"PHASE7\_DEV\_SPLIT\_V3|"} \mathbin{\|} \text{salt} \mathbin{\|} \text{"|"} \mathbin{\|} \text{sig}(C))$
  3. Sort ascending by $(h(C), \text{sig}(C))$; ranks $0 \dots \lfloor K p / q \rfloor - 1$ receive candidate `A_DEV`, remaining ranks receive candidate `B_DEV`.

Because Stage 2 completes BEFORE Stage 3 track-specific hard boundaries, Track B hard-boundary quarantine in Stage 3 NEVER alters `A_DEV` rank assignments (`0` shift of `A_DEV`) and NEVER transfers a quarantined `B_DEV` component to `A_DEV` (`0` transfer to Track A).

### 5.3 Stage 3 — Per-Partition Hard-Exclusion Matrix (Synchronized with Track B1 V3 & Card #9 A111)

| Candidate Partition | Stage-1 Universal Boundaries | `known_h80_shared` | `H80` RNA-Rfam `effective_reference_coverage` | `Card #5` and `Card #6` Boundary | General Hit / Screening Gaps | Action on Hard Failure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B_DEV` | HARD (`QUARANTINED`) | **HARD** (`True` -> `QUARANTINED`) | **HARD** (`!= COMPLETE` -> `QUARANTINED`; `18/80 PARTIAL` or `UNKNOWN` CANNOT pass, even if `h80_protein` is `80/80 COMPLETE`) | **HARD** (`conflict=True` or `audit != AUDITED_NO_CONFLICT` -> `QUARANTINED`) | Disclosure axis in `B_DEV` | Whole component -> `QUARANTINED`; `0` transfer to `A_DEV`; `0` shift of `A_DEV` |
| `B_TEST` | HARD (`QUARANTINED`) | **HARD** (`True` -> `QUARANTINED`) | **HARD** (`!= COMPLETE` -> `QUARANTINED`; `18/80 PARTIAL` or `UNKNOWN` CANNOT pass, even if `h80_protein` is `80/80 COMPLETE`) | **HARD** (`conflict=True` or `audit != AUDITED_NO_CONFLICT` -> `QUARANTINED`) | Disclosure axis in `B_TEST`; enforced in `strict_rna_unseen` | Whole component -> `QUARANTINED`; `0` transfer to `A_TEST` |
| `A_TEST` (default mode) | HARD (`QUARANTINED`, applied FIRST) | Explicit exposure-stratification disclosure axis | Explicit exposure-stratification disclosure axis; per `Card #9 A111`, unresolved coverage caveats prohibit confirmatory claims of RNA independence | Explicit disclosure axis | Explicit disclosure axis | Stage-1 failure -> `QUARANTINED`; `0` transfer to `B_TEST` |
| `A_TEST` (`a_test_strict_rna_unseen_mode=True`) | HARD (`QUARANTINED`, applied FIRST) | HARD (`True` -> `QUARANTINED`) | HARD (`!= COMPLETE` -> `QUARANTINED`) | Explicit disclosure axis | HARD (`has_general_screened_hit`, `has_unscreened_short_rna`, `has_unassignable` -> `QUARANTINED`) | Whole component -> `QUARANTINED`; `0` transfer to `B_TEST` |
| `A_DEV` | HARD (`QUARANTINED`, applied FIRST) | Explicit disclosure axis | Explicit disclosure axis | Explicit disclosure axis | Explicit disclosure axis | Stage-1 failure -> `QUARANTINED`; `0` transfer to `B_DEV` |

**Explicit Non-Transfer Guarantee**: Every Stage-3-quarantined component records `candidate_partition_before_track_hard_audit`, `quarantine_stage = STAGE3_TRACK_HARD_BOUNDARY`, `partition = QUARANTINED`, and `transferred_from_quarantined_track = False`. Quarantined Track B components (`B_DEV` or `B_TEST`) are NEVER transferred to Track A (`A_DEV` or `A_TEST`), and quarantined Track A components are NEVER transferred to Track B.

### 5.4 Conditional Deductive Consequence for Track B Under `18/80` `H80` RNA-Rfam Coverage (`Codex #2 §287 #1`)

Because `H80` RNA-Rfam coverage (`effective_reference_coverage == COMPLETE`) is enforced as a **HARD exclusion boundary on BOTH `B_DEV` AND `B_TEST`**, and because `H80` protein coverage (`80/80 COMPLETE`) NEVER substitutes for `H80` RNA-Rfam coverage, the rules entail the following **exact conditional deductive consequence**:

> **Conditional Rule Deduction (NOT an empirical claim on real data)**:
> **IF** the locked `H80` RNA-Rfam reference source remains `18/80` (`PARTIAL`, `62/80` missing) **AND** `H80` RNA-Rfam is enforced as a hard exclusion boundary on BOTH `B_DEV` and `B_TEST`, **THEN** every candidate component in `B_DEV` and every candidate component in `B_TEST` fails Stage-3 `TRACK_B_H80_REFERENCE_COVERAGE_INCOMPLETE`, leaving:
> - `G_dev_enrolled(B_DEV) = 0` admissible components, AND
> - `G_test_enrolled(B_TEST) = 0` admissible components,
> which immediately triggers pre-test **`STOP_AT_ADAPTER`** (`summary.track_b_pretest_admissibility.pretest_adapter_status == "STOP_AT_ADAPTER"`).

**Mandatory Governance Prohibitions**:
1. This statement is strictly a **conditional logical deduction from the locked rules** — Stage-0 tooling has **NOT** executed on real PDB/mmCIF data and does **NOT** claim that the underlying natural cohort is empty.
2. Proceeding with Track B1 on real data requires resolving the upstream `H80` RNA-Rfam reference coverage gap to verified `80/80 COMPLETE` BEFORE locking the roster (or halting at pre-test `STOP_AT_ADAPTER`).
3. It is **strictly forbidden** to weaken/alter the hard-exclusion matrix, substitute `H80` protein `80/80` coverage for `H80` RNA-Rfam `18/80` coverage, or borrow Track A (`A_DEV` / `A_TEST`) components to salvage Track B sample count.

---

## 6. Locked Enrollment Rule & Distinct Subscripts for Enrolled vs. Active-Fit Weights

### 6.1 Single Locked Enrollment Rule Under `token_cap`

Full global connected components and their global `lex_min_member_id` are ALWAYS preserved intact in audit logs. Under `token_cap` (default `1024`), V3 retains the single locked enrollment rule:

- **`ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN"`**
- A component enrolls iff it is assigned to a clean active partition (`A_DEV`, `B_DEV`, `B_TEST`, `A_TEST`) AND `any_member_le_cap == True` (at least one member satisfies `token_count <= token_cap`).
- Its **sole enrolled representative** is deterministically:
  $$\text{enrolled\_representative\_entry\_id}(C) = \min_{\text{lex}}\{m.\text{entry\_id} : m \in C,\; m.\text{token\_count} \le \text{token\_cap}\}$$
- The enrolled representative is **locked upon enrollment** with **zero post-enrollment substitution** (`representative_locked_on_enrollment = True`, `post_enrollment_substitution_allowed = False`).
- Clean components whose members all exceed `token_cap` remain in their global clean partition with `enrolled_under_token_cap = False`, `enrolled_representative_entry_id = None`, and `enrollment_excluded_reason = "NO_MEMBER_LE_TOKEN_CAP"`.
- Quarantined components NEVER enroll (`enrollment_excluded_reason = "QUARANTINED"`).

### 6.2 Strict Separation of Registry Enrolled Weights vs. Downstream Track B1 Active-Fit Weights (`Codex #2 §287 #1`)

Stage-0 registry partitioning operates strictly on metadata (ZERO supervision labels or pairwise utilities). Therefore, V3 assigns **distinct mathematical subscripts and distinct JSON keys** separating **all-enrolled partition weights** (computed in `dualtrack_registry_v3.py`) from **active-fit pairwise training weights** (computed strictly downstream inside Track B1 training folds after binding DEV supervision):

| Weight System & Ownership | Family Denominator Symbol | Per-Family Target Count Symbol | Family Weight Formula & JSON Key | Target Weight Formula & JSON Key | `G == 0` Zero-Family Exception |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Registry Enrolled DEV** (`A_DEV`, `B_DEV`; computed in `dualtrack_registry_v3.py`) | **`G_dev_enrolled`** (all clean enrolled DEV components with `any_member_le_cap`) | **`n_enrolled(f)`** (`n_enrolled`, count of cap-satisfying members in component `f`) | **`W_enrolled_fam`** = `1 / G_dev_enrolled` (exact rational; sums to `1` across enrolled families) | **`W_enrolled_tgt`** = `1 / (G_dev_enrolled * n_enrolled(f))` (exact rational; sums to `W_enrolled_fam` per family and `1` overall) | When `G_dev_enrolled == 0`: NO division; `component_weights = []`, `enrolled_weight_status = "ZERO_ENROLLED_FAMILIES_NO_WEIGHTS"`, `zero_family_exception_triggered = True`; for `B_DEV` triggers pre-test `STOP_AT_ADAPTER`. |
| **Registry Enrolled TEST** (`A_TEST`, `B_TEST`; computed in `dualtrack_registry_v3.py`) | **`G_test_enrolled`** (all clean enrolled TEST components with `any_member_le_cap`) | **`n_enrolled(f) = 1`** (sole locked representative `enrolled_representative_entry_id`) | **`W_enrolled_fam`** = `1 / G_test_enrolled` (exact rational; sums to `1` across enrolled families) | **`W_enrolled_tgt`** = `1 / G_test_enrolled` on the sole locked representative (exact rational) | When `G_test_enrolled == 0`: NO division; `component_weights = []`, `enrolled_weight_status = "ZERO_ENROLLED_FAMILIES_NO_WEIGHTS"`, `zero_family_exception_triggered = True`; maps to `NO_ESTIMAND` in mutually empty evaluation or pre-test `STOP_AT_ADAPTER` for `B_TEST`. |
| **Downstream Track B1 Active-Fit Training** (strictly downstream in Track B1 V3; NEVER computed in Stage-0 registry) | **`G_fit_active`** (`<= G_dev_enrolled`, training families with `>= 1` strict ordered valid pair `u_i - u_j > 1e-12`) | **`n_fit_active(f)`** (`<= n_enrolled(f)`, targets in active family `f` with `>= 1` valid ordered pair) | **`W_fit_fam`** = `1 / G_fit_active` | **`W_fit_tgt`** = `1 / (G_fit_active * n_fit_active(f))` (split `1/2` pos / `1/2` neg across `n_vp(t)` valid pairs) | When `G_fit_active == 0` (or `G_fit_active < 2` for CV): Track B1 halts fail-closed (`TrackB1InfeasibleTrainingError`, `STOP_AT_ADAPTER`); zero-valid-pair enrolled families remain preserved inside planned evaluation denominator `G_dev_enrolled` (NEVER dropped). |

**Invariant**: Neither denominator ever overwrites the other: `G_fit_active <= G_dev_enrolled` and `n_fit_active(f) <= n_enrolled(f)` hold by construction, and Stage-0 registry outputs explicitly mark `computed_in_stage0_registry = False` for all `*_fit_*` quantities.

---

## 7. Strict-RNA-Unseen Three-Valued Classification (`EXCLUDED > UNDECIDABLE > ELIGIBLE`)

Strict-RNA-unseen classification evaluates component-wide OR flags (with entry-level audit reported separately and never conflated):

| Strict-RNA-Unseen Status | Priority | Exact Criteria (Component-Wide OR) |
| :--- | :--- | :--- |
| `EXCLUDED` | 1 (Highest — strictly dominates `UNDECIDABLE`) | Affirmative disqualifier present: `PRE_CUTOFF` dev window, OR `OUTSIDE_LOCKED_TIME_WINDOWS`, OR `CROSS_TIME_WINDOW_BRIDGE`, OR `comp_known_h80_shared == True` (`KNOWN_H80_SHARED`), OR `comp_has_general_screened_hit == True` (`CANDIDATE_GENERAL_SCREENED_HIT`), OR `PROTECTED_CONFLICT`, OR `PROTECTED_BRIDGE_DETECTED`, OR `TRACK_B_CARD5_CARD6_CONFLICT`. |
| `UNDECIDABLE` | 2 | Zero exclusion reasons, AND at least one required proof is missing: `GRAPH_EDGE_AUDIT_UNAUDITED` / `MISSING_EDGE`, OR `INVALID_OR_MISSING_RELEASE_DATE`, OR `UNKNOWN_OR_MISSING_TOKEN_COUNT`, OR `PROTECTED_UNKNOWN_UNPROVEN` (`UNAUDITED` / `MISSING_EDGE`), OR `TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED` / `MISSING_EDGE`, OR `TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE`, OR `comp_has_unscreened_short_rna == True`, OR `comp_has_unassignable == True`, OR `effective_reference_coverage` (`H80` RNA-Rfam) is `PARTIAL` or `UNKNOWN`. |
| `ELIGIBLE` | 3 (Lowest) | Clean `A_TEST` or `B_TEST` component (zero quarantine reasons), `comp_known_h80_shared == False`, `comp_has_general_screened_hit == False`, `comp_all_screened_no_hit == True`, `effective_reference_coverage == COMPLETE` (`H80` RNA-Rfam), `comp_all_proven_disjoint == True`, zero `PROTECTED_BRIDGE`, and `conflict_graph_edge_audit == AUDITED_COMPLETE`. |

Whenever `undecidable_component_count > 0`, the registry sets `all_components_decidable = False`, `absence_claimed = False`, and `absence_claimed_for_undecidable = False`. Every `UNDECIDABLE` component records `rfam_overlap_absence_proven = False` and `absence_claimed = False`.

---

## 8. Determinism, Fail-Closed Implementation & Strict `-I -B` Test Discipline (`Codex #1 §457.1`)

1. **Zero `ast.Assert`**: Both `dualtrack_registry_v3.py` and `test_dualtrack_registry_v3.py` MUST contain `0` `ast.Assert` statements. All validations and post-condition invariant checks raise explicit `ValueError`.
2. **Zero Banned Imports**: Neither file may import `socket`, `urllib`, `requests`, `http`, `torch`, or `protenix`. Hostname logging uses `os.uname().nodename`.
3. **Strict Payload Separation**:
   - `deterministic_payload`: 100% deterministic canonical JSON content (verified free of operational keys by `_check_no_forbidden_keys`).
   - `deterministic_payload_sha256`: SHA-256 hex digest of canonical JSON bytes (`sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False`).
   - `operational_metadata`: runtime execution provenance (`generated_at_utc`, `python_version`, `pid`, `hostname`, `elapsed_ms`, `module_sha256`, `sys_flags`, `python_hash_seed_env`, `python_hash_seed_env_effective`, `python_hash_seed_ignored_due_to_isolated_mode`, `hash_probe_str_hash`).
4. **Strict `-I -B` Cold-Start Discipline (`Codex #1 §457.1`)**:
   - Under Python `-I` (`sys.flags.isolated == 1`, `sys.flags.ignore_environment == 1`), Python ignores `PYTHONHASHSEED`. Accordingly, `operational_metadata` explicitly reports `python_hash_seed_ignored_due_to_isolated_mode = True` and `python_hash_seed_env_effective = False`, and default Gate 0 `test_08` NEVER claims `PYTHONHASHSEED` took effect under `-I`.
   - Default Gate 0 `test_08` executes strictly `2×` isolated cold-start subprocesses passing explicit `["-I", "-B"]` (plus `"-O"` when `not __debug__`), verifies exact `sys.flags` (`isolated=1`, `dont_write_bytecode=1`, `ignore_environment=1`, `optimize=0 or 1`), and proves bit-exact identical `deterministic_payload` bytes and `deterministic_payload_sha256`.
   - Any non-`-I` `PYTHONHASHSEED` invariance check (`101` vs `987654`, proving distinct `hash_probe_str_hash` and identical `deterministic_payload_sha256`) lives strictly in an explicitly separate optional helper (`run_optional_non_isolated_hashseed_check`) invoked ONLY via `--run-optional-non-isolated-hashseed-check` with explicit metadata stating `isolated = 0` and `ignore_environment = 0`.

---

## 9. Gate 0 V3 Synthetic Verification Matrix

All tests in `test_dualtrack_registry_v3.py` use strictly anonymous synthetic IDs (`SYN_*`), zero real PDB IDs, zero coordinates, and zero network/GPU calls, with explicit `THIS_DIR` insertion into `sys.path`:

| Gate 0 V3 Test | Verified Normative Requirement |
| :--- | :--- |
| Test 1 | Global pre-filter bridge-edge preservation across `>1024`-token and cross-window intermediates; `QUARANTINE_COMPONENT` date and token-count policies. |
| Test 2 | Component-wide OR `(True, True)` preservation, restored V1 three-count table with explicit `N_entries` / `N_components` / `N_entries` denominators, multi-chain simultaneous screening flags, and distinction between `has_general_screened_hit` and `known_h80_shared`. |
| Test 3 | Exhaustive D1 conservative reference-coverage cross-regression matrix (`72/72` cells: 4 `global` × 6 `counts` `(None, 0/80, 1/80, 18/80, 79/80, 80/80)` × 3 `member`, strictly containing all 48 V2 cells), `H80` protein (`80/80 COMPLETE`) vs `H80` RNA-Rfam (`18/80 PARTIAL`) separation proving protein `80/80` NEVER overrides RNA-Rfam `18/80`, fail-closed invalid counts, and `EXCLUDED` strictly dominating `UNDECIDABLE`. |
| Test 4 | Zero empty-set ambiguity (`PROVEN_DISJOINT` requires `AUDITED_NO_CONFLICT`, 64-hex `provenance_manifest_sha256`, and non-empty `dedup_evidence_id`), `UNAUDITED`/`MISSING_EDGE` quarantine at entry and graph level, and `UNKNOWN_UNPROVEN` mandatory quarantine. |
| Test 5 | Per-partition hard-exclusion matrix (`B_DEV` and `B_TEST` hard quarantine on `H80`, `18/80` partial RNA-Rfam coverage even with `80/80` protein coverage, Card #5/#6 conflict/unaudited, with `0` transfer to Track A and `0` shift of `A_DEV`), conditional deductive `STOP_AT_ADAPTER` consequence (`G_dev_enrolled=0` and `G_test_enrolled=0`), `A_TEST` disclosure mode + Card #9 A111 caveat vs `a_test_strict_rna_unseen_mode=True`, and pairwise disjointness across all 5 partitions. |
| Test 6 | Locked enrollment rule `ANY_MEMBER_LE_CAP_LEX_MIN`, distinct enrolled subscripts (`G_dev_enrolled`, `G_test_enrolled`, `n_enrolled`, `W_enrolled_fam`, `W_enrolled_tgt`) vs downstream active-fit contract (`G_fit_active`, `n_fit_active(f)`, `W_fit_fam`, `W_fit_tgt`), explicit `G == 0` zero-family exception (empty input, over-cap partition, and `18/80` Track B), and 10× shuffle / metadata mutation invariance. |
| Test 7 | Fail-closed schema validation, static AST `0 ast.Assert` audit, static AST zero banned imports audit, `THIS_DIR` in `sys.path` check, synthetic-ID hygiene audit, and Markdown spec table column consistency audit (0 mismatches, zero unescaped pipes in cells). |
| Test 8 | Strict `-I -B` (`+ -O` when optimized) `2×` isolated cold-start subprocess execution logging exact `sys.flags`, explicit `python_hash_seed_ignored_due_to_isolated_mode = True` honesty (never claiming `PYTHONHASHSEED` took effect under `-I`), bit-exact identical `deterministic_payload_sha256`, and strict separation from `operational_metadata`. |
