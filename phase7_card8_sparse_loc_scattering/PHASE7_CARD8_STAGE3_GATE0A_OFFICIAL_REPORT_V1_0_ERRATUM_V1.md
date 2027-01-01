# Phase 7 Card #8 — Stage III (`Gate 0A`) Official Closure Report `V1.0` — Bound Erratum `V1`

> **STATUS**: Frozen, authoritative companion erratum bound to `PHASE7_CARD8_STAGE3_GATE0A_OFFICIAL_REPORT_V1_0.md` (`25,059 B`, `0444 0:0`, SHA-256 `6dd850c98d5f20256084da816ed76c652c0a9bedddeb003b87728476be6207a9`).
> **PRESERVATION RULE**: `PHASE7_CARD8_STAGE3_GATE0A_OFFICIAL_REPORT_V1_0.md` (`6dd850c9...`) is preserved **100% untouched** (`0444 0:0`). This erratum MUST be read jointly with `V1.0` and takes precedence **strictly** on the enumerated items below (incorporating all findings of `Codex #1 §445` and `Codex #2 §275`).
> **UNCHANGED VERDICT**: Stage III **Option A** closure (`Stage III Confirmatory Go/No-Go = STOP`, `confirmatory_real_data_promoted = False`, `downstream_status = UNEXECUTED`), the preserved frozen `V1.9` machine verdict (`COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE` / `FAILED_RETRIEVAL_OR_LOCAL_STEP`, `STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6` [`UNPROVEN_CONSERVATIVE_STOP`], `observed_counts_conditional_only = True`, `power_audit = None`, NOT `EMPTY_REAL_ESTIMAND`, NOT `ABSENT`, incomplete descriptive census), and all offline exact-integer capacity counterproof numbers at `q = 0.50, Δ* = 0.15` remain **100% unchanged**. Zero additional live execution, zero `V1.10`, zero retries, zero manual adjudication, and zero GPU/model execution are requested or authorized.

---

## Erratum 1 (`Codex #1 §445.2` & `Codex #2 §275 #2`) — Separate `E1` / `E2` Family Upper Bounds Under Edge Addition (`V1.0` §5.1, Line 101)

- **Superseded wording (`V1.0` L101)**: `proving G_true <= α = 22 (and G_E2 <= G_E1 <= 22, never pooled).`
- **Authoritative replacement**:
  - `E2 ⊆ E1` is strictly an **entry-level** nesting constraint (`E2_entries ⊆ E1_entries`). Because `card8_gate0a_registry_v1_9.py` (`L1809–1823`, `L2089–2104`) constructs the **induced subgraph** on each question's eligible entry set separately and counts connected components per question, entry nesting does **NOT** imply `G_E2 <= G_E1` when new conflict edges may be added.
  - **Minimal reproducible counterexample** (independently verified by `Codex #1 §445.2` using frozen `solve_four_denominators_for_question` across all 6 vertex permutations and by `Codex #2 §275 #2`): on three vertices `{A, B, C}` with initial edge `A–B` (two disjoint cliques `{A, B}` and `{C}`), joint eligible sets `E1 = {A, B, C}` and `E2 = {A, C}` satisfy `E2 ⊆ E1` and initially yield `(G_E1, G_E2) = (2, 2)`. Preserving `A–B` and adding bridge edge `B–C` connects `E1` into a single component (`G_E1 = 1`), whereas removing bridge vertex `B` leaves `E2 = {A, C}` disconnected (`G_E2 = 2`) without retracting any edge or violating `E2 ⊆ E1`.
  - **Exact valid bound**: Fixing the `71`-entry `R2` unexposed candidate set and existing confirmed edges, under any completion that selects a subset (allowing equality) of those `71` vertices and preserves or adds conflict edges, choosing one representative per final family in either question produces an independent set in the original `71`-vertex confirmed graph (`α = 22`). Consequently, **`E2_entries ⊆ E1_entries`**, and separately **`G_E1 <= 22`** and **`G_E2 <= 22`** (never pooled or summed across questions). The stronger inequality `G_E2 <= G_E1` holds only under the narrower restriction where the current `22` disjoint cliques remain unchanged and only vertices are filtered (zero new inter-clique edges). Neither the two separate `<= 22` bounds nor the graph-free `<= 71` / `<= 181` capacity counterproofs are affected.

---

## Erratum 2 (`Codex #2 §275 #1`) — `SASBDB` Phase 2 `SASDA54` Truncated Top-Level Key List (`V1.0` §3, Line 65)

- **Superseded wording (`V1.0` L65)**: `Phase 2 code #1 SASDA54 (HTTP 200, 4,889 B) returned 40 top-level keys (fits, experiment, etc.) with no top-level publication(s) key`
- **Authoritative replacement**:
  - In `card8_gate0a_census_v1_9.py` (`L3386`), failure diagnostics sort the JSON top-level keys and persist only the **first 40 sorted top-level keys** (`sorted(keys)[:40]`); the total top-level key count is not stored in the receipt. Therefore, the sealed `V1.9` receipt proves **at least 40** top-level keys and records the **first 40 sorted top-level keys** (not that the total equals exactly 40).
  - Separately, `card8_gate0a_census_v1_9.py` (`L3239–3240`, `L3297–3301`) checks the **full** parsed key set for predefined publication-join fields, so the recorded failure reason `ERR_SASBDB_SUMMARY_INCOMPLETE_JOIN_AXES:SASDA54:mol=['fits'],pub=[]` (`HTTP 200`, `4,889 B`, `0/1` protocol-parsed, `341` not attempted, `FAILED_AFTER_SEND_ZERO_PARSED`, zero scattering curves accessed) remains exact and unchanged.

---

## Erratum 3 (`Codex #2 §275 #3`) — In-Sentence Scope Qualification of `q = 0.50` Power Maxima (`V1.0` §5.2, Line 119)

- **Superseded wording (`V1.0` L119)**: `Under primary R2, complete-pair power cannot exceed 36.81% even with zero conflict edges, and cannot exceed 9.80% (or 2.76% under 5% stress) on the confirmed conflict graph (α = 22).`
- **Authoritative replacement**:
  - Under primary `R2` **at the planning-interval point `q = 0.50, Δ* = 0.15`**, exact complete-pair power across all integers `G` in `[0, 71]` cannot exceed **`36.8093015%`** (even with zero conflict edges), and across all integers `G` in `[0, 22]` on the confirmed conflict graph (`α = 22`) cannot exceed **`9.7988243%`** under complete pairs or **`2.7560118%`** under `5%` worst-case missingness stress (these are therefore upper bounds on the **guaranteed worst-case power across `q ∈ [0.20, 0.50]`**, NOT pointwise upper bounds at every individual `q`). For exact reference at the opposite endpoint `q = 0.20, Δ* = 0.15`, complete-pair power is `79.84778676%` at `G = 71` and `11.64022418%` at `G = 22`. Because `Pre-Lock v1.0` requires `>= 80%` power for **every** `q ∈ [0.20, 0.50]`, refutation at `q = 0.50` alone conclusively rules out confirmatory promotion for every integer `G <= 181` (and `G <= 182`).

---

## Erratum 4 (`Codex #2 §275 #4` & `Codex #1 §445.3`) — Units, Lock-Bound Scope, UT Payload vs. Full Files, Probe Versions, Git Commit Coverage, & Table Formatting

1. **`cmscan_rfam_14_9` Units (`V1.0` L63)**:
   - `38` is `n_queries_with_hits` (distinct queried RNA sequences with at least one hit), `45` is hit rows, and `43` (of which `30` are in `R2` unexposed) are **in-frame / `R2`-unexposed PDB entries** carrying the unscreened short-RNA (`<10 nt`) flag — NOT counts of unique RNA sequences.
2. **Controller `START_LOCK` Inputs vs. External 13-File Frozen Bundle (`V1.0` L31 & L47)**:
   - Inside `LIVE_GATE0A_START_LOCK.json`, the frozen controller verifies **10 manifest-bound inputs**: `7` `bound_files` (`prelock`, `stage2_report`, `annex`, `power`, `registry`, `census`, `controller`), `2` `referenced_manifests` (`local_assets`, `historical_80`), and the live manifest (`card8_gate0a_live_manifest_v1_9.json`) itself. The **external 13-file frozen `V1.9` audit bundle** adds the **`3` cold-start offline UT receipt files**, which are verified externally and are NOT individually registered inside `START_LOCK`.
3. **Offline UT Receipts — Shared Canonical Payload vs. Individual Full Files (`V1.0` L47)**:
   - `7,884 B` and SHA-256 `985e7da14e6ba83311ad855b58abf059b0e7c6160872aae15392c67c4c169418` refer specifically to the identical canonical **`deterministic_payload`** across all 3 cold-start `V1.9` offline UT runs. The 3 full sealed UT receipt JSON files (relative to `gate0a_real_evidence_census/gate0a_offline_ut_v1_9_out/`, all `0444 0:0`, differing only in run timestamps/durations) are:

| Full UT Receipt File | Bytes | Mode and Owner | Full-File SHA-256 |
|---|---:|---|---|
| `card8_gate0a_v1_9_offline_ut_run1_nobody.json` | `8710` | `0444 0:0` | `62555e63ea2cfaee8e8b2cdc4a88ffe6f30093271cb452a7ff5c3980bd539e99` |
| `card8_gate0a_v1_9_offline_ut_run2_nobody.json` | `8710` | `0444 0:0` | `f40fb6e999e2aeaa2cc970de1883f802efc9f1f033d5c899c42ea6c538e81e6d` |
| `card8_gate0a_v1_9_offline_ut_run3_root.json` | `8690` | `0444 0:0` | `08596921fbea3c1a297da44549abf994dd3e9b65cb5f434948fe01f413a95908` |

4. **Executed vs. Unexecuted Auxiliary Engineering Probes (`V1.0` L129)**:
   - On the `Codex #1` engineering channel (never sent to or approved by `Codex #2`), **executed** auxiliary probes were **`endpoint_probe_v2`–`v6` and `endpoint_probe_v8`**. Both **`endpoint_probe_v1`** and **`endpoint_probe_v7`** were audited and archived without execution authorization and were **never executed**.
5. **Historical Git Commit Coverage of `LIVE_GATE0A_WORKER_RUN.log` (`V1.0` L38)**:
   - In historical mirror commits `744d75f` (`275/278` blobs tracked in commit tree) and `1faed73` (`276/279` blobs tracked in commit tree), the three `32 B` sealed worker logs (`gate0a_real_evidence_census/live_gate0a_v1_3_lock/LIVE_GATE0A_WORKER_RUN.log`, `live_gate0a_v1_7_lock/LIVE_GATE0A_WORKER_RUN.log`, and `live_gate0a_v1_9_lock/LIVE_GATE0A_WORKER_RUN.log`, each `0444 0:0`, SHA-256 `97dbaef03cedda61fd38f1dded62b6f17bdf0789aba1831bea415ba532c01424`, containing only empty stdout/stderr headers) existed on the local mirror working tree (`279/279` on disk) but were excluded from Git tracking by `.gitignore:27:*.log`.
   - The subsequent Stage III closure commit adds exact 3-path negation exceptions to `.gitignore` solely for those three sealed worker logs (touching zero unrelated logs, zero private vault, and zero Git history), tracks all three files along with this bound `ERRATUM_V1`, and verifies **100% (`280/280`) Git commit-tree blob parity** directly against `SHA256SUMS_PHASE7_CARD8`.
6. **Markdown Table Pipe Escaping (`V1.0` L65)**:
   - In `V1.0` §3 Line 65, unescaped set-cardinality bars (`|A|=336, |B|=9, |A ∩ B|=3, |A ∪ B|=342`) inside a 5-column Markdown table row could split columns under naive pipe-delimited parsing. The intended counts are `count(A) = 336`, `count(B) = 9` (all on `9Y10`), `count(A ∩ B) = 3`, and `count(A ∪ B) = 342`. Both this erratum and the synced public repository summaries use zero unescaped pipes inside table cells.
