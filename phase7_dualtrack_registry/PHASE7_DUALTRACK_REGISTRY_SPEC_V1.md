# Phase 7 Dual-Track Registry Specification (V1)

- **Document ID**: `PHASE7_DUALTRACK_REGISTRY_SPEC_V1`
- **Stage**: Phase 7 Stage-0 (Pure-CPU, Zero-Network, Zero-GPU, Zero-Coordinate Metadata Partitioning)
- **Normative Governance**: `Codex #1 §453.3`, `Codex #2 §283`, `Card #8 V1.9`, `Card #9`
- **Reference Implementation**: `dualtrack_registry_v1.py`
- **Verification Suite**: `test_dualtrack_registry_v1.py`

---

## 1. Scope & Shared Backbone Contract

This specification defines the unified, cross-track, whole-component family partitioner for Phase 7 dual-track evaluation and development governance.

All tracks governed by this registry share a single, unmodified base checkpoint:
- **Checkpoint**: `Raw protenix-v2.pt`
- **Training Cutoff**: `2021-09-30` (inclusive)
- **Checkpoint Digest Prefix**: `8f931f97...`

### 1.1 Stage-0 Isolation & Purity Invariants

1. **Pure-CPU, Zero-Network, Zero-GPU**: Registry construction executes deterministically using Python standard library primitives only.
2. **Zero Coordinate / Prediction / Deliverability Dependence**: Partition assignment, quarantine decisions, and representative selection depend strictly on pre-locked structural metadata and conflict-graph topology—never on atomic coordinates, predicted structures, evaluation metrics, difficulty scores, or deliverability status.
3. **Zero Access to Sealed Benchmarks or Real PDB/mmCIF Coordinates**: Stage-0 tooling operates exclusively on abstract metadata manifests and anonymous synthetic Gate 0 fixtures.

---

## 2. Dual-Track Time Windows & Strict Date Contract

Every record carries an ISO-8601 release date (`YYYY-MM-DD`) defining its temporal window relative to the unmodified `Raw protenix-v2.pt` cutoff (`2021-09-30`):

| Time Window Enum | Inclusive Date Range | Target Clean Partition(s) | Governance Track |
| :--- | :--- | :--- | :--- |
| `PRE_CUTOFF` | `<= 2021-09-30` | `A_DEV` or `B_DEV` (whole-component hash split) | Shared Pre-Cutoff Dev Pool (Track A `Card #9` & Track B1) |
| `B_TEST_WINDOW` | `[2021-10-01, 2025-06-30]` | `B_TEST` | Track B1 Evaluation Window |
| `A_TEST_WINDOW` | `[2025-07-01, 2027-01-01]` | `A_TEST` | Track A (`Card #9`) Evaluation Window |
| `POST_A_TEST_WINDOW` | `> 2027-01-01` | `QUARANTINED` | Outside Locked Track Windows |
| `INVALID_OR_MISSING_DATE` | Missing / invalid under `QUARANTINE_COMPONENT` policy | `QUARANTINED` | Unverifiable Temporal Provenance |

### 2.1 Window Contiguity & ISO-8601 Date Validation

1. **Contiguity Invariant**: Configured window boundaries MUST satisfy:
   - `b_test_start == pre_cutoff_max + 1 day`
   - `b_test_start <= b_test_end`
   - `a_test_start == b_test_end + 1 day`
   - `a_test_start <= a_test_end`
2. **Strict Full-String Date Check**: Every date string MUST match `^\d{4}-\d{2}-\d{2}$`, parse via `datetime.date.fromisoformat`, and round-trip identically (`parsed.isoformat() == raw`). Timestamps, slash-delimited dates, compact `YYYYMMDD`, non-padded single-digit months/days, whitespace-padded strings, and impossible calendar dates (e.g., `2021-02-29`) are rejected.
3. **Dual Date Policy (Fail-Closed by Default)**:
   - `DatePolicy.FAIL_CLOSED` (default): Any invalid or missing (`None`, `""`, malformed, non-string) release date raises `ValueError` immediately before graph partitioning.
   - `DatePolicy.QUARANTINE_COMPONENT`: Permits ingesting raw upstream catalogs containing `None` or unparseable date strings by retaining those entries in the global conflict graph (never dropping them) and forcing their entire connected component into `QUARANTINED` with reason `INVALID_OR_MISSING_RELEASE_DATE`.

---

## 3. Global Conflict Graph Mandate (Build FIRST, Filter NEVER)

Per `Codex #1 §453.3` and `Codex #2 §283`, the undirected global conflict graph $G = (V, E)$ **MUST be constructed FIRST across ALL entries** before any date windowing, track filtering, or token-cap bucketing (`<= 1024`).

### 3.1 Graph Construction Order

```
[1. Strict Schema Validation]
        |
        v
[2. Undirected Global Conflict Graph G = (V, E) over ALL Entries]
    - Union of explicit ConflictEdges + feature-group cliques across 5 bridge channels
        |
        v
[3. Exact Connected Components (Deterministic Lex-Min Ordering)]
        |
        v
[4. Component-Wide OR Aggregation across ALL 4 Risk/Coverage Axes]
        |
        v
[5. Whole-Component Quarantine Audit (Atomic: NEVER Split)]
        |
        v
[6. Whole-Component Partition Assignment: A_DEV, B_DEV, B_TEST, A_TEST, QUARANTINED]
        |
        v
[7. Deterministic Lex-Min Representative Selection (Eligibility-Locked)]
        |
        v
[8. Post-Partition Token-Cap Projection (any_member_le_cap vs all_members_le_cap)]
        |
        v
[9. Strict-RNA-Unseen 3-Valued Classification (ELIGIBLE / EXCLUDED / UNDECIDABLE)]
        |
        v
[10. Canonical deterministic_payload + SHA-256 | Separated operational_metadata]
```

### 3.2 Five Conflict Bridge Channels

Edges in $G$ are formed by the union of explicit undirected `ConflictEdge` records and implicit cliques induced by shared cluster/group identifiers across five typed channels:

1. `PROTEIN_HOMOLOGY` (`protein_cluster_ids` / explicit edge): sequence or structural protein family homology.
2. `RNA_HOMOLOGY` (`rna_cluster_ids` / explicit edge): Rfam, Infernal/cmscan, or RNA sequence/structure homology.
3. `COMPLEX_BRIDGE` (`complex_group_ids` / explicit edge): shared biological assembly, multimer, or subunit complex relationship.
4. `SOURCE_BRIDGE` (`source_group_ids` / explicit edge): shared study, deposition, or provenance cluster.
5. `PROTECTED_BRIDGE` (`protected_bridge_ids` / explicit edge): direct or indirect linkage to any protected, sealed, or prohibited benchmark boundary.

**Validation Rules**:
- Dangling edge endpoints (referencing an unknown `entry_id`) and self-loops (`source_id == target_id`) MUST fail closed with `ValueError`.
- Empty or whitespace-only feature-group identifiers MUST fail closed with `ValueError` (absent membership MUST be represented by an empty sequence `()`, never `""`).

### 3.3 Bridge-Edge Preservation Theorem

If an entry $u$ in `PRE_CUTOFF` (`<= 2021-09-30`) is linked to an entry $v$ in `A_TEST_WINDOW` (`[2025-07-01, 2027-01-01]`) through an intermediate entry $w$ that exceeds the token cap (e.g., `token_count = 2048 > 1024`) or sits in `B_TEST_WINDOW`, constructing $G$ before filtering preserves the path $u - w - v$. Consequently, $\{u, w, v\}$ forms a single connected component spanning multiple time windows and is **quarantined as a whole**. Any pipeline that pre-filters by token cap or date window before graph construction breaks this bridge and causes silent train-test or cross-track leakage; such pre-filtering is strictly forbidden.

---

## 4. Four Distinct Coverage & Conflict Axes (Entry-Level & Component-Wide OR)

All four axes are tracked independently per entry AND aggregated across **ALL members** of each connected component using **component-wide OR** (never representative-only, never collapsed into mutually exclusive scalar labels).

### 4.1 Axis (a): `known_h80_shared` (`bool`)

- **Entry semantics**:
  - `True`: Entry has confirmed shared Rfam/homology overlap with the `H80` reference panel.
  - `False`: No confirmed `H80` overlap observed for this entry.
- **Card #8 `V1.9` Coverage Caveat (MANDATORY)**: In `Card #8 V1.9`, `H80` Rfam coverage was **`PARTIAL: 18/80` assessed, `62/80` missing**. Therefore, `known_h80_shared == False` MUST NEVER be interpreted as proof of absence of shared Rfam unless Axis (b) proves adequate screening (`SCREENED_NO_HIT`) AND Axis (c) proves `COMPLETE` reference coverage.
- **Component-wide OR**: `comp_known_h80_shared = OR_{m in C} m.known_h80_shared`.

### 4.2 Axis (b): `candidate_screening_coverage`

Allowed values:
- `SCREENED_HIT`: Candidate RNA passed screening and yielded a confirmed homology/Rfam hit.
- `SCREENED_NO_HIT`: Candidate RNA passed screening with adequate length/QC and yielded no hit against the screened reference set.
- `UNASSIGNABLE`: Candidate RNA failed assignment or could not be reliably screened.
- `UNSCREENED_SHORT_RNA`: Candidate RNA fell below screening length requirements and was NOT screened.

**Component-wide OR**: Track all boolean presence flags across ALL members of $C$:
- `has_screened_hit`
- `has_screened_no_hit`
- `has_unassignable`
- `has_unscreened_short_rna`
- `has_candidate_screening_gap = has_unassignable OR has_unscreened_short_rna`
- `all_screened_no_hit = AND_{m in C} (m.candidate_screening_coverage == SCREENED_NO_HIT)`

### 4.3 Orthogonal 2D Risk Pairs & `(True, True)` Preservation

When Member 1 carries `known_h80_shared=True` (`SCREENED_HIT`) and Member 2 in the same component carries `known_h80_shared=False` (`UNSCREENED_SHORT_RNA`), component-wide OR yields:
- `(comp_known_h80_shared, comp_has_unscreened_short_rna) = (True, True)`
- `(comp_known_h80_shared, comp_has_candidate_screening_gap) = (True, True)`

Both dimensions MUST remain orthogonal so `(True, True)` is preserved losslessly after component merge.

### 4.4 Axis (c): `reference_side_coverage`

Allowed values:
- `COMPLETE`: 100% of the reference panel has been assessed.
- `PARTIAL`: Reference panel assessment is incomplete (e.g., `H80` `18/80` assessed, `62/80` missing).
- `UNKNOWN`: Reference-side coverage is unaudited or unknown.

**Component-wide OR**: Track `has_complete`, `has_partial`, `has_unknown`, `all_complete`. Conservative worst-case precedence is `UNKNOWN > PARTIAL > COMPLETE`. If a registry-level `global_reference_coverage` is configured, effective reference coverage combines the registry-level coverage with each component's member coverage under the same worst-case precedence. Furthermore, if `h80_assessed_count < h80_total_count`, configuring `global_reference_coverage == COMPLETE` fails closed with `ValueError`.

### 4.5 Axis (d): `protected_and_cross_track_audit`

Allowed values:
- `PROVEN_DISJOINT`: Positive audit proof that the entry is disjoint from all protected, sealed, and prohibited benchmarks and cross-track leakage boundaries.
- `CONFLICT`: Entry collides with or belongs to a protected, sealed, or prohibited set.
- `UNKNOWN_UNPROVEN`: Protected/cross-track disjointness has NOT been proven.

**Component-wide OR**: Track `has_proven_disjoint`, `has_conflict`, `has_unknown_unproven`, `has_protected_bridge`, and `all_proven_disjoint`. Conservative worst-case precedence is `CONFLICT > UNKNOWN_UNPROVEN > PROVEN_DISJOINT`.

### 4.6 Mandatory Separation of Entry-Level and Component-OR Counts

Reports MUST ALWAYS tabulate and present separately:
1. **`risk_axis_counts_entry_level`**: Each entry counted strictly by its own raw flags (denominator = $N_{\text{entries}}$).
2. **`risk_axis_counts_component_or.by_component`**: Each connected component counted once by its component-wide OR flags (denominator = $N_{\text{components}}$).
3. **`risk_axis_counts_component_or.by_member_inherited_component_or`**: Each entry counted using its enclosing component's OR flags (denominator = $N_{\text{entries}}$), making component-wide risk propagation directly auditable against entry-level counts.

Conflating entry-level counts with component-OR counts is strictly prohibited.

---

## 5. Whole-Component Quarantine Policy

A connected component $C$ is assigned to **`QUARANTINED`** (atomically, across ALL members—**NEVER split**) if ANY of the following hold:

| Quarantine Reason | Trigger Condition (Component-Wide) |
| :--- | :--- |
| `INVALID_OR_MISSING_RELEASE_DATE` | Any member has invalid or missing release date (under `DatePolicy.QUARANTINE_COMPONENT`). |
| `OUTSIDE_LOCKED_TIME_WINDOWS` | Any member has `release_date > 2027-01-01` (`POST_A_TEST_WINDOW`). |
| `CROSS_TIME_WINDOW_BRIDGE` | Component spans `> 1` distinct `TimeWindow` value (e.g., `PRE_CUTOFF` bridged to `B_TEST_WINDOW` or `A_TEST_WINDOW`, or `B_TEST_WINDOW` bridged to `A_TEST_WINDOW`). |
| `PROTECTED_CONFLICT` | Any member has `protected_and_cross_track_audit == CONFLICT`. |
| `PROTECTED_BRIDGE_DETECTED` | Any member carries non-empty `protected_bridge_ids`, or any edge in $C$ has `edge_type == PROTECTED_BRIDGE`. |
| `PROTECTED_UNKNOWN_UNPROVEN` | Any member has `protected_and_cross_track_audit == UNKNOWN_UNPROVEN`. |

**Invariants**:
- No entry in a component with `UNKNOWN_UNPROVEN` protection may ever enter `A_DEV`, `B_DEV`, `B_TEST`, or `A_TEST`.
- No component may be partially quarantined or split across partitions.

---

## 6. Deterministic Whole-Component Partitioning (`A_DEV` vs `B_DEV`)

Clean components (zero quarantine reasons) are assigned atomically by their sole verified time window:
- `A_TEST_WINDOW` -> **`A_TEST`**
- `B_TEST_WINDOW` -> **`B_TEST`**
- `PRE_CUTOFF` -> mutually exclusive **`A_DEV`** or **`B_DEV`** via pre-locked cryptographic hash order.

### 6.1 Pre-Locked Cryptographic Hash Order Protocol

Let $\mathcal{C}_{\text{pre}}$ be the set of $K$ clean `PRE_CUTOFF` connected components:
1. For each component $C \in \mathcal{C}_{\text{pre}}$, form its injective canonical member signature:
   $$\text{sig}(C) = \text{canonical\_json}(\text{sorted}(\{m.\text{entry\_id} : m \in C\}))$$
2. Compute the SHA-256 sort digest using the pre-locked `dev_split_salt`:
   $$h(C) = \text{SHA256}(\text{"PHASE7\_DEV\_SPLIT\_V1|"} \mathbin{\|} \text{salt} \mathbin{\|} \text{"|"} \mathbin{\|} \text{sig}(C))$$
3. Order $\mathcal{C}_{\text{pre}}$ strictly ascending by $(h(C), \text{sig}(C))$.
4. Given the pre-locked exact rational split ratio $(p, q)$ (`a_dev_ratio_numerator = 1`, `a_dev_ratio_denominator = 2` by default):
   $$n_{A} = \left\lfloor \frac{K \cdot p}{q} \right\rfloor$$
   - Ranks $0, 1, \dots, n_A - 1$ are assigned whole-component to **`A_DEV`**.
   - Ranks $n_A, \dots, K - 1$ are assigned whole-component to **`B_DEV`**.

This protocol uses exact integer arithmetic and cryptographic hashing over canonical member IDs only—zero outcome, difficulty, token-length, date, coordinate, or input-ordering information.

---

## 7. Deterministic Representative Selection & Post-Partition Token-Cap Projection

### 7.1 Representative Selection

- Components are ordered deterministically by their lexicographically smallest `entry_id` (`lex_min_member_id`).
- For every **eligible** component (assigned to `A_DEV`, `B_DEV`, `B_TEST`, or `A_TEST`), its representative is locked strictly as:
  $$\text{representative\_entry\_id}(C) = \min_{\text{lex}}\{m.\text{entry\_id} : m \in C\}$$
- For `QUARANTINED` components, `representative_entry_id` is `None`.
- Representative selection has **zero** dependence on atomic coordinates, predictions, deliverability, token counts, dates within window, or input row order.

### 7.2 Token-Cap Projection (`token_cap`, default `1024`)

Token-cap bucketing is computed **strictly after** global component construction and partition assignment, preserving exact global components:
- `any_member_le_cap`: `True` iff at least one member of $C$ satisfies `token_count <= token_cap`.
- `all_members_le_cap`: `True` iff every member of $C$ satisfies `token_count <= token_cap`.
- For eligible components under `any_member_le_cap`, the registry reports both the global component representative (`representative_entry_id`) and the deterministic lexicographically smallest cap-satisfying member (`cap_eligible_representative_entry_id`), making any cap boundary discrepancy transparent.

---

## 8. Separate Strict-RNA-Unseen Subset Classification

Strict-RNA-unseen classification uses explicit three-valued epistemic logic (`ELIGIBLE`, `EXCLUDED`, `UNDECIDABLE`) evaluated over component-wide OR flags (and separately tabulated at entry level for audit comparison):

| Strict-RNA-Unseen Status | Exact Criteria (Component-Wide OR) |
| :--- | :--- |
| **`EXCLUDED`** | Affirmative disqualifier present: `PRE_CUTOFF` dev partition (`A_DEV`/`B_DEV`), OR `comp_known_h80_shared == True`, OR `has_screened_hit == True`, OR `PROTECTED_CONFLICT`, OR `PROTECTED_BRIDGE_DETECTED`, OR `CROSS_TIME_WINDOW_BRIDGE`, OR `OUTSIDE_LOCKED_TIME_WINDOWS`. |
| **`UNDECIDABLE`** | Not `EXCLUDED`, AND at least one required positive proof is missing: effective `reference_side_coverage` is `PARTIAL` or `UNKNOWN` (e.g., Card #8 `V1.9` `H80` `18/80` assessed, `62/80` missing), OR `has_unscreened_short_rna == True`, OR `has_unassignable == True`, OR `PROTECTED_UNKNOWN_UNPROVEN`, OR `INVALID_OR_MISSING_RELEASE_DATE`. |
| **`ELIGIBLE`** | Clean post-cutoff test partition (`A_TEST` or `B_TEST`, zero quarantine reasons) AND `comp_known_h80_shared == False` AND `all_screened_no_hit == True` AND effective `reference_side_coverage == COMPLETE` AND `all_proven_disjoint == True` AND zero `PROTECTED_BRIDGE`. |

### 8.1 Explicit Epistemic Non-Claim Guarantee

- The strict-RNA-unseen subset is explicitly permitted to be **empty** (`DECIDABLE_EMPTY`) or **`UNDECIDABLE`** (`UNDECIDABLE_NO_ELIGIBLE_CLAIMED` / `PARTIALLY_UNDECIDABLE`).
- Whenever `undecidable_component_count > 0`, the payload sets `all_components_decidable = False`, `absence_claimed = False`, and `absence_claimed_for_undecidable = False` (and each undecidable component carries `rfam_overlap_absence_proven = False` and `absence_claimed = False`): the registry NEVER claims absence of shared Rfam from incomplete reference coverage (`PARTIAL`/`UNKNOWN`) or unscreened short RNAs.

---

## 9. Determinism, Fail-Closed Implementation & Payload Separation

1. **Zero Runtime `assert`**: `dualtrack_registry_v1.py` MUST contain `0` `ast.Assert` statements. All schema checks and post-condition invariants raise explicit `ValueError`.
2. **Strict Payload Separation**: Top-level JSON output separates:
   - `deterministic_payload`: 100% deterministic canonical content (zero timestamps, PIDs, hostnames, paths, or runtime nondeterminism).
   - `deterministic_payload_sha256`: SHA-256 hex digest of `json.dumps(deterministic_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")`.
   - `operational_metadata`: runtime execution provenance (`generated_at_utc`, `python_version`, `pid`, `hostname`, `elapsed_ms`, `module_sha256`).
3. **Cold-Start Bit-Exactness**: Two independent cold-start subprocess invocations (including under distinct `PYTHONHASHSEED` values) MUST produce bit-exact identical `deterministic_payload` bytes and `deterministic_payload_sha256`.

---

## 10. Gate 0 Synthetic Verification Matrix

All tests in `test_dualtrack_registry_v1.py` use 100% anonymous synthetic identifiers (`SYN_*`), zero real PDB IDs, zero coordinates, and zero network/GPU calls:

| Gate 0 Test | Verified Normative Requirement |
| :--- | :--- |
| Test 1 | Global pre-filter bridge-edge preservation across `>1024`-token and cross-window intermediates; post-partition token-cap projection. |
| Test 2 | Component-wide OR `(True, True)` preservation (`known_h80_shared=True` + `UNSCREENED_SHORT_RNA`); divergence between entry-level `(False, False)` and component-OR `(False, False)`. |
| Test 3 | `H80` `PARTIAL` (`18/80` assessed, `62/80` missing) reference coverage forces strict-RNA-unseen status `UNDECIDABLE` (`absence_claimed=False`, never `ELIGIBLE`). |
| Test 4 | `UNKNOWN_UNPROVEN` protected isolation proof forces whole-component `QUARANTINED` (never enters `A_DEV`, `B_DEV`, `B_TEST`, `A_TEST`). |
| Test 5 | Disjointness and whole-component integrity across `A_DEV`, `B_DEV`, `B_TEST`, `A_TEST`, `QUARANTINED` (0 shared entries, 0 split components). |
| Test 6 | Deterministic lexicographical representative invariance to input shuffling, edge reversal, cluster-list shuffling, and non-identity metadata mutations. |
| Test 7 | Fail-closed schema validation (invalid ISO dates, duplicates, unknown enums, invalid edges/configs) and `0 ast.Assert` static AST check on `dualtrack_registry_v1.py`. |
| Test 8 | `2×` cold-start subprocess execution (distinct `PYTHONHASHSEED`) verifying bit-exact identical `deterministic_payload` SHA-256 and strict separation from `operational_metadata`. |
