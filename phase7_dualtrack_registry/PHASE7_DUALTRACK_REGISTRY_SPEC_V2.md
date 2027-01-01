# Phase 7 Dual-Track Registry Specification (V2)

- **Document ID**: `PHASE7_DUALTRACK_REGISTRY_SPEC_V2`
- **Stage**: Phase 7 Stage-0 (Pure-CPU, Zero-Network, Zero-GPU, Zero-Coordinate Metadata Partitioning)
- **Normative Governance**: `Codex #1 §453.3 / §455.1 / §455.2`, `Codex #2 §283 / §285 #1`, `Card #8 V1.9`, `Card #9`
- **Reference Implementation**: `dualtrack_registry_v2.py`
- **Verification Suite**: `test_dualtrack_registry_v2.py`
- **V1 Baseline (Frozen Untouched)**: `PHASE7_DUALTRACK_REGISTRY_SPEC_V1.md`, `dualtrack_registry_v1.py`, `test_dualtrack_registry_v1.py`

---

## 1. Scope, V2 Closure Summary & Shared Backbone Contract

This specification defines the unified, cross-track, whole-component family partitioner (V2) for Phase 7 dual-track evaluation and development governance. V2 preserves all V1 invariants and closes every V1 audit finding from `Codex #1 §455.1 / §455.2` and `Codex #2 §285 #1`:

| Audit ID | V2 Normative Closure |
| :--- | :--- |
| D1 (`Codex #1 §455.2`, `Codex #2 §285 #1`) | Mandatory conservative reference-coverage merge over `(global_reference_coverage, count_derived_coverage, component_member_ref_coverage)` with precedence `UNKNOWN > PARTIAL > COMPLETE`; partial counts (e.g., `18/80`) enforce `PARTIAL` even when `global_reference_coverage` is omitted; omitted counts or `0/80` yield `UNKNOWN`; `COMPLETE` fails closed unless verified `assessed == total > 0`; `80/80` never overrides `PARTIAL` or `UNKNOWN`; `EXCLUDED` strictly dominates `UNDECIDABLE`. |
| R108 Narrowing (`Codex #2 §285 #1`) | Narrowed bridge-breaking statement: pre-filtering *may* break bridges and cause silent leakage whenever a bridge vertex is removed with no alternate path remaining. |
| Empty-Set Disambiguation (`Codex #2 §285 #1`) | Explicit separation of `AUDITED_NO_CONFLICT` from `UNAUDITED` and `MISSING_EDGE`; `PROVEN_DISJOINT` strictly requires `AUDITED_NO_CONFLICT` plus non-empty 64-hex `provenance_manifest_sha256` and non-empty `dedup_evidence_id` (never granted solely from empty `protected_bridge_ids`); explicit graph-level `conflict_graph_edge_audit`. |
| Per-Partition Hard-Exclusion Matrix (`Codex #2 §285 #1`) | Explicit 3-stage check order separating Stage-1 universal hard boundaries from Stage-3 track-specific hard boundaries (`B_TEST` and `B_DEV` enforce `H80`, Card #5, Card #6, complete reference coverage, and protected isolation as HARD boundaries; quarantined Track B components are NEVER transferred to Track A; `A_TEST` enforces protected/cross-window/cross-track as HARD boundaries and treats `H80` as an explicit disclosure axis unless `a_test_strict_rna_unseen_mode=True`). |
| General Hit vs H80 & Multi-Chain Flags (`Codex #2 §285 #1`) | Orthogonal entry-level screening booleans (`has_general_screened_hit`, `has_screened_no_hit`, `has_unassignable`, `has_unscreened_short_rna`) allowing a single multi-chain entry to carry simultaneous flags; explicit distinction between `has_general_screened_hit` (any Rfam hit) and `known_h80_shared` (confirmed H80 overlap). |
| Locked Token-Cap Enrollment (`Codex #2 §285 #1`) | Single locked enrollment rule `ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN"`; full global components and global `lex_min_member_id` preserved in audit logs; sole enrolled representative locked as `lex_min` among cap-satisfying members with zero post-enrollment substitution; unknown/missing `token_count` fails closed or quarantines whole component; explicit Track B1 multi-target `B_DEV` equal-family weighting (`1/G_active`, `1/(G_active * n_f)`) vs single-representative `B_TEST`/`A_TEST` linkage. |
| Subprocess Flag Logging (`Codex #1 §455.1`) | Explicit `-I -B` (plus `-O` when optimized) cold-start subprocess execution recording exact `sys.flags` (`isolated`, `dont_write_bytecode`, `optimize`), PLUS a separate non-`-I` pair with distinct `PYTHONHASHSEED` (`101` vs `987654`) verifying genuine hash-seed invariance. |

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
[8. Locked Token-Cap Enrollment (ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN") & Weight Accounting]
        |
        v
[9. Strict-RNA-Unseen 3-Valued Classification (EXCLUDED > UNDECIDABLE > ELIGIBLE)]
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

A single multi-chain entry may contain multiple RNA chains with distinct screening outcomes (e.g., Chain A has a general Rfam hit, Chain B is an unscreened short RNA, Chain C is unassignable). Therefore, entry-level candidate screening uses four **orthogonal boolean flags** rather than a single mutually exclusive enum:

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

### 4.3 Axis (c): Mandatory Conservative Reference-Coverage Merge (D1 Closure)

Reference-side coverage is evaluated by taking the conservative worst case across **ALL THREE** sources with strict precedence **`UNKNOWN > PARTIAL > COMPLETE`**:

$$\text{effective\_reference\_coverage}(C) = \text{worst\_case}\big(\text{global\_reference\_coverage},\; \text{count\_derived\_coverage}(a, T),\; \{m.\text{reference\_side\_coverage} : m \in C\}\big)$$

where $\text{count\_derived\_coverage}(a, T)$ is derived from `(h80_assessed_count, h80_total_count)` as follows:

| `h80_assessed_count` / `h80_total_count` | Validation Behavior | `count_derived_coverage` | Permitted `global_reference_coverage` |
| :--- | :--- | :--- | :--- |
| Exactly one of the two is `None` | Fail closed (`ValueError`) | N/A | N/A |
| `total <= 0`, `assessed < 0`, `assessed > total`, or non-int/bool | Fail closed (`ValueError`) | N/A | N/A |
| Both `None` (omitted) | Valid unless `global == COMPLETE` (raises `ValueError`) | `UNKNOWN` | `None`, `PARTIAL`, `UNKNOWN` |
| `assessed == 0` with `total > 0` (e.g., `0/80`) | Valid unless `global == COMPLETE` (raises `ValueError`) | `UNKNOWN` | `None`, `PARTIAL`, `UNKNOWN` |
| `0 < assessed < total` (e.g., `18/80`) | Valid unless `global == COMPLETE` (raises `ValueError`) | `PARTIAL` | `None`, `PARTIAL`, `UNKNOWN` |
| `assessed == total > 0` (e.g., `80/80`) | Valid for all `global` values | `COMPLETE` | `None`, `COMPLETE`, `PARTIAL`, `UNKNOWN` |

**Mandatory Consequences**:
1. Partial counts (`18/80`) ALWAYS force `count_derived_coverage = PARTIAL`, EVEN WHEN `global_reference_coverage` is `None`/omitted. An entry with `has_screened_no_hit=True` (no hits/gaps), `PROVEN_DISJOINT`, `known_h80_shared=False`, member `COMPLETE`, `18/80`, and `global_reference_coverage=None` yields `effective_reference_coverage = PARTIAL`, `strict_rna_unseen.status = UNDECIDABLE`, and `absence_claimed = False`.
2. Verified `80/80` (`count_derived_coverage = COMPLETE`) NEVER overrides a `PARTIAL` or `UNKNOWN` value from `global_reference_coverage` or any component member.
3. Explicit `global_reference_coverage == COMPLETE` fails closed with `ValueError` unless verified `h80_assessed_count == h80_total_count > 0`.

### 4.4 Axis (d): Protected & Cross-Track Audit (Zero Empty-Set Ambiguity)

Each entry explicitly separates its audit status (`ProtectedAuditStatus`: `PROVEN_DISJOINT`, `CONFLICT`, `UNKNOWN_UNPROVEN`) from its audit observation (`AuditObservationStatus`: `AUDITED_NO_CONFLICT`, `AUDITED_CONFLICT`, `UNAUDITED`, `MISSING_EDGE`) and cryptographic evidence pointers:

- `provenance_manifest_sha256`: 64-character lowercase hexadecimal SHA-256 digest of the provenance manifest (`^[0-9a-f]{64}$`).
- `dedup_evidence_id`: non-empty clean identifier linking to the executed deduplication/isolation audit artifact.

**Fail-Closed Rules**:
1. `PROVEN_DISJOINT` MUST NEVER be granted solely from empty `protected_bridge_ids`. Any record claiming `protected_and_cross_track_audit == PROVEN_DISJOINT` MUST provide `protected_audit_observation == AUDITED_NO_CONFLICT`, a valid 64-hex `provenance_manifest_sha256`, AND a non-empty `dedup_evidence_id`; otherwise schema validation fails closed with `ValueError`.
2. `protected_audit_observation == AUDITED_CONFLICT` requires `protected_and_cross_track_audit == CONFLICT`; `CONFLICT` with `AUDITED_NO_CONFLICT` fails closed with `ValueError`.
3. `UNAUDITED` and `MISSING_EDGE` observations are explicitly distinguished from `AUDITED_NO_CONFLICT` and trigger `PROTECTED_AUDIT_UNAUDITED` / `PROTECTED_AUDIT_MISSING_EDGE` alongside `PROTECTED_UNKNOWN_UNPROVEN`.

### 4.5 Axis (e): Card #5 / Card #6 Conflict & Audit Status

Each entry carries:
- `card5_card6_conflict: bool` (default `False`)
- `card5_card6_audit_status: AuditObservationStatus` (default `UNAUDITED` — never silently treated as `AUDITED_NO_CONFLICT`)

Contradictory pairs (`card5_card6_conflict=True` with `AUDITED_NO_CONFLICT`, or `card5_card6_conflict=False` with `AUDITED_CONFLICT`) fail closed with `ValueError`.

---

## 5. Explicit Per-Partition Hard-Exclusion Matrix & Three-Stage Check Order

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
  2. $h(C) = \text{SHA256}(\text{"PHASE7\_DEV\_SPLIT\_V2|"} \mathbin{\|} \text{salt} \mathbin{\|} \text{"|"} \mathbin{\|} \text{sig}(C))$
  3. Sort ascending by $(h(C), \text{sig}(C))$; ranks $0 \dots \lfloor K p / q \rfloor - 1$ receive candidate `A_DEV`, remaining ranks receive candidate `B_DEV`.

Because Stage 2 completes BEFORE Stage 3 track-specific hard boundaries, Track B hard-boundary quarantine in Stage 3 NEVER alters `A_DEV` rank assignments and NEVER transfers a quarantined `B_DEV` component to `A_DEV`.

### 5.3 Stage 3 — Per-Partition Hard-Exclusion Matrix

| Candidate Partition | Universal Stage-1 Boundaries | `known_h80_shared` | `effective_reference_coverage` | Card #5 and Card #6 Boundary | General Hit / Screening Gaps | Action on Hard Failure |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B_TEST` | HARD (`QUARANTINED`) | HARD (`True` -> `QUARANTINED`) | HARD (`!= COMPLETE` -> `QUARANTINED`; `18/80` `PARTIAL` or `UNKNOWN` CANNOT pass) | HARD (`conflict=True` or `audit != AUDITED_NO_CONFLICT` -> `QUARANTINED`) | Disclosure axis in `B_TEST`; enforced in `strict_rna_unseen` | Whole component -> `QUARANTINED`; NEVER transferred to `A_TEST` |
| `B_DEV` | HARD (`QUARANTINED`) | HARD (`True` -> `QUARANTINED`) | HARD (`!= COMPLETE` -> `QUARANTINED`) | HARD (`conflict=True` or `audit != AUDITED_NO_CONFLICT` -> `QUARANTINED`) | Disclosure axis in `B_DEV` | Whole component -> `QUARANTINED`; NEVER transferred to `A_DEV` |
| `A_TEST` (default mode) | HARD (`QUARANTINED`) | Explicit disclosure axis | Explicit disclosure axis | Explicit disclosure axis | Explicit disclosure axis | Stage-1 failure -> `QUARANTINED`; NEVER transferred to `B_TEST` |
| `A_TEST` (`a_test_strict_rna_unseen_mode=True`) | HARD (`QUARANTINED`) | HARD (`True` -> `QUARANTINED`) | HARD (`!= COMPLETE` -> `QUARANTINED`) | Explicit disclosure axis | HARD (`has_general_screened_hit`, `has_unscreened_short_rna`, `has_unassignable` -> `QUARANTINED`) | Whole component -> `QUARANTINED`; NEVER transferred to `B_TEST` |
| `A_DEV` | HARD (`QUARANTINED`) | Explicit disclosure axis | Explicit disclosure axis | Explicit disclosure axis | Explicit disclosure axis | Stage-1 failure -> `QUARANTINED`; NEVER transferred to `B_DEV` |

**Explicit Non-Transfer Guarantee**: Every Stage-3-quarantined component records `candidate_partition_before_track_hard_audit`, `quarantine_stage = STAGE3_TRACK_HARD_BOUNDARY`, `partition = QUARANTINED`, and `transferred_from_quarantined_track = False`. Quarantined Track B components (`B_TEST` or `B_DEV`) are NEVER reassigned to Track A (`A_TEST` or `A_DEV`), and quarantined Track A components are NEVER reassigned to Track B.

---

## 6. Single Locked Enrollment Rule Under `token_cap` & Track B1 DEV vs TEST Linkage

### 6.1 Locked Enrollment & Sole Representative Rule

Full global connected components and their global `lex_min_member_id` are ALWAYS preserved intact in audit logs. Under `token_cap` (default `1024`), V2 locks ONE explicit enrollment rule:

- **`ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN"`**
- A component enrolls into active set $G$ iff it is assigned to a clean active partition (`A_DEV`, `B_DEV`, `B_TEST`, `A_TEST`) AND `any_member_le_cap == True` (at least one member satisfies `token_count <= token_cap`).
- Its **sole enrolled representative** entering $G$ is deterministically:
  $$\text{enrolled\_representative\_entry\_id}(C) = \min_{\text{lex}}\{m.\text{entry\_id} : m \in C,\; m.\text{token\_count} \le \text{token\_cap}\}$$
- The enrolled representative is **locked upon enrollment** with **zero post-enrollment substitution** (`representative_locked_on_enrollment = True`, `post_enrollment_substitution_allowed = False`).
- Clean components whose members all exceed `token_cap` remain in their global clean partition for full eligibility-flow accounting with `enrolled_under_token_cap = False`, `enrolled_representative_entry_id = None`, and `enrollment_excluded_reason = "NO_MEMBER_LE_TOKEN_CAP"`.
- Quarantined components NEVER enroll (`enrolled_under_token_cap = False`, `enrolled_representative_entry_id = None`, `enrollment_excluded_reason = "QUARANTINED"`).

### 6.2 Multi-Target DEV vs Single-Representative TEST Linkage (Track B1 & Track A)

To keep Track B1 DEV optimization and Track B1 / Track A TEST evaluation strictly reconciled without component weighting drift:

| Partition Role | Targets Entering Partition Pipeline | Component (Family) Weighting | Per-Target Weighting |
| :--- | :--- | :--- | :--- |
| `B_DEV` (Track B1 DEV) and `A_DEV` (Track A DEV) | Multi-target DEV mode: ALL cap-satisfying members $T_f = \{m \in f : m.\text{token\_count} \le \text{token\_cap}\}$ across all $G_{\text{active}}$ enrolled components $f$ | Equal family weight $1 / G_{\text{active}}$ (exact rational `numerator=1, denominator=G_active`) | Equal target weight within family $1 / (G_{\text{active}} \cdot n_f)$ where $n_f$ is the count of cap-satisfying members in $T_f$; total family weight sums identically to $1 / G_{\text{active}}$ and global weight sums identically to $1$ |
| `B_TEST` (Track B1 TEST) and `A_TEST` (Track A TEST) | Single locked representative mode: ONE sole locked representative `enrolled_representative_entry_id` per enrolled component $f \in \{1, \dots, G_{\text{active}}\}$ (zero post-enrollment substitution) | Equal family weight $1 / G_{\text{active}}$ (exact rational `numerator=1, denominator=G_active`) | $1 / G_{\text{active}}$ on the sole locked representative (`n_f = 1` enrolled representative per component); full eligibility flow accounting reported alongside `all_members_le_cap` audit projection |

---

## 7. Strict-RNA-Unseen Three-Valued Classification (`EXCLUDED > UNDECIDABLE > ELIGIBLE`)

Strict-RNA-unseen classification evaluates component-wide OR flags (with entry-level audit reported separately and never conflated):

| Strict-RNA-Unseen Status | Priority | Exact Criteria (Component-Wide OR) |
| :--- | :--- | :--- |
| `EXCLUDED` | 1 (Highest — strictly dominates `UNDECIDABLE`) | Affirmative disqualifier present: `PRE_CUTOFF` dev window, OR `OUTSIDE_LOCKED_TIME_WINDOWS`, OR `CROSS_TIME_WINDOW_BRIDGE`, OR `comp_known_h80_shared == True` (`KNOWN_H80_SHARED`), OR `comp_has_general_screened_hit == True` (`CANDIDATE_GENERAL_SCREENED_HIT`), OR `PROTECTED_CONFLICT`, OR `PROTECTED_BRIDGE_DETECTED`, OR `TRACK_B_CARD5_CARD6_CONFLICT`. |
| `UNDECIDABLE` | 2 | Zero exclusion reasons, AND at least one required proof is missing: `GRAPH_EDGE_AUDIT_UNAUDITED` / `MISSING_EDGE`, OR `INVALID_OR_MISSING_RELEASE_DATE`, OR `UNKNOWN_OR_MISSING_TOKEN_COUNT`, OR `PROTECTED_UNKNOWN_UNPROVEN` (`UNAUDITED` / `MISSING_EDGE`), OR `TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED` / `MISSING_EDGE`, OR `comp_has_unscreened_short_rna == True`, OR `comp_has_unassignable == True`, OR `effective_reference_coverage` is `PARTIAL` or `UNKNOWN`. |
| `ELIGIBLE` | 3 (Lowest) | Clean `A_TEST` or `B_TEST` component (zero quarantine reasons), `comp_known_h80_shared == False`, `comp_has_general_screened_hit == False`, `comp_all_screened_no_hit == True`, `effective_reference_coverage == COMPLETE`, `comp_all_proven_disjoint == True`, zero `PROTECTED_BRIDGE`, and `conflict_graph_edge_audit == AUDITED_COMPLETE`. |

Whenever `undecidable_component_count > 0`, the registry sets `all_components_decidable = False`, `absence_claimed = False`, and `absence_claimed_for_undecidable = False`. Every `UNDECIDABLE` component records `rfam_overlap_absence_proven = False` and `absence_claimed = False`.

---

## 8. Determinism, Fail-Closed Implementation & Operational Metadata Separation

1. **Zero `ast.Assert`**: Both `dualtrack_registry_v2.py` and `test_dualtrack_registry_v2.py` MUST contain `0` `ast.Assert` statements. All validations and post-condition invariant checks raise explicit `ValueError`.
2. **Zero Banned Imports**: Neither file may import `socket`, `urllib`, `requests`, `http`, `torch`, or `protenix`. Hostname logging uses `os.uname().nodename`.
3. **Strict Payload Separation**:
   - `deterministic_payload`: 100% deterministic canonical JSON content (verified free of operational keys by `_check_no_forbidden_keys`).
   - `deterministic_payload_sha256`: SHA-256 hex digest of canonical JSON bytes (`sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False`).
   - `operational_metadata`: runtime execution provenance (`generated_at_utc`, `python_version`, `pid`, `hostname`, `elapsed_ms`, `module_sha256`, `sys_flags`, `python_hash_seed_env`, `hash_probe_str_hash`).
4. **Dual Cold-Start & Hash-Seed Verification (`Codex #1 §455.1`)**:
   - Pair A executes 2× cold-start subprocesses with explicit `["-I", "-B"]` (plus `"-O"` when `not __debug__`) and logs exact `sys.flags` (`isolated`, `dont_write_bytecode`, `optimize`).
   - Pair B executes 2× cold-start subprocesses WITHOUT `-I` (with `["-B"]` plus `"-O"` when `not __debug__`) under distinct `PYTHONHASHSEED` values (`101` vs `987654`), confirming distinct active hash seeds (`hash_probe_str_hash`) AND bit-exact identical `deterministic_payload` bytes and SHA-256 across all four runs.

---

## 9. Gate 0 V2 Synthetic Verification Matrix

All tests in `test_dualtrack_registry_v2.py` use strictly anonymous synthetic IDs (`SYN_*`), zero real PDB IDs, zero coordinates, and zero network/GPU calls:

| Gate 0 V2 Test | Verified Normative Requirement |
| :--- | :--- |
| Test 1 | Global pre-filter bridge-edge preservation across `>1024`-token and cross-window intermediates; `QUARANTINE_COMPONENT` date and token-count policies. |
| Test 2 | Component-wide OR `(True, True)` preservation, entry-level vs component-OR separation, multi-chain simultaneous screening flags, and distinction between `has_general_screened_hit` and `known_h80_shared`. |
| Test 3 | Exhaustive D1 conservative reference-coverage cross-regression matrix (`global in (None, COMPLETE, PARTIAL, UNKNOWN)` × `counts in (None, 0/80, 18/80, 80/80)` × `member in (COMPLETE, PARTIAL, UNKNOWN)`), `80/80` not overriding `PARTIAL`/`UNKNOWN`, fail-closed `COMPLETE` conflicts, and `EXCLUDED` dominating `UNDECIDABLE`. |
| Test 4 | Zero empty-set ambiguity (`PROVEN_DISJOINT` requires `AUDITED_NO_CONFLICT`, 64-hex `provenance_manifest_sha256`, and non-empty `dedup_evidence_id`), `UNAUDITED`/`MISSING_EDGE` quarantine at entry and graph level, and `UNKNOWN_UNPROVEN` mandatory quarantine. |
| Test 5 | Per-partition hard-exclusion matrix (`B_TEST` and `B_DEV` hard quarantine on `H80`, `18/80` partial coverage, Card #5/#6 conflict/unaudited, with zero transfer to Track A; `A_TEST` disclosure mode vs `a_test_strict_rna_unseen_mode=True`; disjointness across all 5 partitions). |
| Test 6 | Locked enrollment rule `ANY_MEMBER_LE_CAP_LEX_MIN`, sole enrolled representative invariance to shuffling/reversals/metadata mutations, exact rational Track B1 `B_DEV` multi-target equal-family weighting vs `B_TEST`/`A_TEST` single-representative linkage. |
| Test 7 | Fail-closed schema validation, static AST `0 ast.Assert` audit, static AST zero banned imports audit, synthetic-ID hygiene audit, and Markdown spec table column consistency audit. |
| Test 8 | `2×` isolated cold-start (`-I -B` + `-O` when optimized) logging exact `sys.flags` PLUS `2×` non-`-I` distinct `PYTHONHASHSEED` (`101` vs `987654`) verifying distinct active hash seeds and bit-exact identical `deterministic_payload` SHA-256 across all four runs. |
