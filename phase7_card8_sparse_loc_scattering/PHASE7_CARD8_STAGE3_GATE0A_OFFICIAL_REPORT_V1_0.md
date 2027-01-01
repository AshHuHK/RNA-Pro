# Phase 7 Card #8 — Stage III (`Gate 0A`: Shared Real-Evidence Metadata-Only Registry, Stratification, & Exact Power Census) Official Closure Report `V1.0`

> **OFFICIAL STAGE III VERDICT**: **CONFIRMATORY REAL-DATA PROMOTION CLOSED / STOP (`Stage III Confirmatory Go/No-Go = STOP`, `confirmatory_real_data_promoted = False`, Downstream Model Execution = Permanently `UNEXECUTED` on Governing Window `[2025-07-01, 2027-01-01]`)**
> **GOVERNING STAGE I PRE-LOCK**: `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` (`55,031 B | 0444 0:0 | sha256 = 220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c`, 3-party `CONVERGED`: `Codex #1 §371` + `Codex #2 §209`). Governing target window: **`release_date` `2025-07-01` to `2027-01-01` inclusive** = half-open UTC **`[2025-07-01T00:00:00Z, 2027-01-02T00:00:00Z)`** (**550 calendar days**).
> **GOVERNING STAGE II CLOSURE**: `PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md` (`9,628 B | 0444 0:0 | sha256 = 9b953ce896e428815c91a4cfb93429565ee39d13605be469bd3910bf647b0f88`, bilaterally `CONVERGED` `OFFICIAL_SEALED_PASS`: `Codex #1 §387` + `Codex #2 §225`; `0o700` private vault `gate0b_official_private_vault_v7/` permanently sealed and excluded).
> **AUTHORIZING / REVIEWING RECORD FOR SEALED `V1.9` EXECUTION**: Executed once on `2027-01-01 UTC` under **`Codex #1 §441 CONVERGED`** (engineering audit & single-shot `--mode live_metadata_only` execution authorization) and **`Codex #2 §271 CONVERGED`** (same-version written statistical, eligibility, missingness, and disclosure review; **`Codex #2` NEVER co-authorized network access, probes, or execution**). Option A closure path (freezing this report without additional live requests) endorsed by **`Codex #1 §443 CONVERGED`** and **`Codex #2 §273`**.

---

## 1. Executive Decision & Strict Separation of Machine Verdict vs. Offline Statistical Counterproof

This report formally closes **Stage III (`Gate 0A`)** for Phase 7 Card #8 under **Option A** (no additional live execution, no `V1.10`, no manual adjudication pass, and zero downstream model/GPU execution):

1. **Preserved Official Frozen `V1.9` Machine Receipt Verdict (Unaltered)**:
   - Terminal controller state: **`COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE`** (`exit_code = 0`, signifying clean fail-closed settlement);
   - Receipt run outcome: **`FAILED_RETRIEVAL_OR_LOCAL_STEP`** (because two auxiliary sources — `SASBDB` Phase 2 and `EuropePMC` on 2 exposed entries — failed closed);
   - Official routing across ALL de-exposure strata `R1–R4` (including primary **`R2`**) and both questions **`E1` (Sparse Interface Localization)** and **`E2` (Joint Conditional Scattering, `E2 ⊆ E1`)**: **`STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6`** (`stop_category = UNPROVEN_CONSERVATIVE_STOP`), **`N_verified_entries = 0`**, **`G_verified = 0`**, **`G_min = 0`**, **`G_max = 22`**, **`G_controlled_min = 0`**, **`G_controlled_max = 22`**, **`observed_counts_conditional_only = True`**, **`power_audit = None`**, **`confirmatory_real_data_promoted = False`**, **`downstream_status = UNEXECUTED`**.
   - **What the frozen receipt does NOT claim**: It does **NOT** claim `EMPTY_REAL_ESTIMAND`, does **NOT** claim `ABSENT` on unretrieved/unparsed entries, does **NOT** establish a proven lower bound `G_min` or exact descriptive candidate count, and does **NOT** claim absence of biological or algorithmic effect.
2. **Separate Offline Necessary-Condition Capacity Counterproof (Why Confirmatory Promotion Is Mathematically Impossible on `[2025-07-01, 2027-01-01]` Without Additional Live Requests)**:
   - Because the governing **eligibility frame** (`frame_complete = True`, `1,645/1,645` entries delivered, `0` parse failures, **`181` in-frame entries**) and the **protein de-exposure graph** (`protein_graph_complete = True`, `Historical-80 = COMPLETE_80`, `MMseqs2 = COMPLETED`, **`71` unexposed entries in `R1–R4`**, `0` unknown) both completed 100%, the fixed window and frozen eligibility rules impose hard integer capacity ceilings on the confirmatory family count `G` — **independently of completing `SASBDB`, `EuropePMC`, or manual adjudication**:
     - **Graph-free, de-exposure-free absolute ceiling**: at most 1 independent cluster per in-frame entry -> **`G <= 181`**;
     - **Graph-free primary `R2` unexposed ceiling**: **`G <= 71`**;
     - **Current confirmed-conflict-graph primary `R2` ceiling** (fixing the 71-entry set and existing confirmed edges): exact independence number **`α = 22`** (`G <= 22`, witnessed by 22 disjoint cliques covering all 71 vertices and a 22-vertex independent set).
   - Under `Pre-Lock v1.0`'s pre-registered two-sided `α = 0.05` (positive direction) sign-test power criterion at **`q = 0.50, Δ* = 0.15`** (weights `p_win = 13/40, p_loss = 7/40, p_tie = 20/40`; passing requires `>= 80% = 4/5` for **every** `q ∈ [0.20, 0.50]`, so a single counterexample at `q = 0.50` refutes the requirement), exact unrounded integer multinomial enumeration over **every integer `G ∈ {0, 1, ..., 182}`** proves that **NO integer `G <= 181` achieves `80%` power even under complete pairs (`k = 0`) and zero conflict edges (`max = 79.5136145% < 80%` at `G = 181`)**, let alone under `R2` (`G <= 71`: max `36.8093015%`; `G <= 22`: max `9.7988243%` complete / `2.7560118%` under `5%` worst-case missingness stress).
   - This offline capacity counterproof is presented **strictly alongside** (never backfilled into) the preserved `V1.9` machine verdict. It applies strictly to the frozen 550-day window, frozen eligibility criteria, and pre-locked confirmatory promotion rules; it does not extrapolate to other calendar windows, modified protocols, or biological claims.

---

## 2. Sealed `Gate 0A V1.9` Execution Provenance, Timing, & 4-File Receipt Registry

- **Execution Environment & Isolation**: Executed once as frozen `root` controller (`run_card8_gate0a_controller_v1_9.py`, `0444 0:0`), verifying all 13 frozen `V1.9` files and manifest `75ee4b59...` pre-lock, acquiring exclusive lock `live_gate0a_v1_9_lock`, and spawning unprivileged `nobody 65534:65534` (zero supplementary groups, `-I -B`, single-thread, hidden GPU) strictly via mandatory Clash proxy (`http://127.0.0.1:7890`, `socks5h://127.0.0.1:7891`, `no_proxy=localhost,127.0.0.1,::1`). Zero coordinates, density maps, scattering curves, sealed references, or GPU computations were accessed.
- **Timing (Lock-Internal vs. External Wrapper Separated)**:
  - Sealed lock-to-terminal duration: **`574 s`** (`9 min 34 s`: `LIVE_GATE0A_START_LOCK.json` `2027-01-01T04:40:51Z` -> `LIVE_GATE0A_TERMINAL_STATE.json` `2027-01-01T04:50:25Z`; first-to-last HTTP request `04:40:54Z` -> `04:50:22Z`).
  - External wrapper timing (AGY-disclosed only, including pre-lock checksum checks; not independently proved by the 4 receipts): `04:40:49Z` -> `04:50:25Z` (`576 s`).
- **Canonical Payload & Search Key-Set Parity (`Codex #1 §441.3`, `Codex #2 §271 #2`)**:
  - Canonical `deterministic_payload` (`ensure_ascii=True + LF`): **`1,626,537 B`**, `det_payload_sha256 = bf5e4644977b8e6a680d29bc1b0293a179b525d85016aad09f59f5a4636e3441`.
  - Four-way `RCSB_SEARCH` unique key-set digest parity (`RCSB_SEARCH` receipt, `source_accounting_reconciled.RCSB_SEARCH`, `per_id_mutually_exclusive_disposition_summary.full_window_search_unique_keys_sha256`, and `raw_entry_ids_sha256` + `RCSB_GRAPHQL`): **exact byte-for-byte match** (`65ba7eb6fa750e09bbed8a090b3669900879f9c8d302005bd82fed5c798702b4`).
- **Four Sealed Live Receipts** (relative to `RFM_rnp_exec/phase7_card8_sparse_loc_scattering/`, mirrored in `github_sync_rna_pro` commit `744d75f`; lock `live_gate0a_v1_9_lock` permanently consumed, `0755 0:0`, output dir `0555 65534:65534`):

| Sealed File | Bytes | Mode & Owner | SHA-256 |
|---|---:|---|---|
| `gate0a_real_evidence_census/live_gate0a_v1_9_lock/LIVE_GATE0A_START_LOCK.json` | `4238` | `0444 0:0` | `02135ca2fb6521480d219f6ea41cba51943a600d556f57aedbd5405dea45923b` |
| `gate0a_real_evidence_census/live_gate0a_v1_9_lock/LIVE_GATE0A_TERMINAL_STATE.json` | `1049` | `0444 0:0` | `1e7e863efb86f3c57b14614fe8a927db3ee8fb32b4f0e96026feca2463f48464` |
| `gate0a_real_evidence_census/live_gate0a_v1_9_lock/LIVE_GATE0A_WORKER_RUN.log` | `32` | `0444 0:0` | `97dbaef03cedda61fd38f1dded62b6f17bdf0789aba1831bea415ba532c01424` |
| `gate0a_real_evidence_census/live_gate0a_v1_9_out/card8_gate0a_v1_9_live_nobody.json` | `1767608` | `0444 65534:65534` | `648197c87f8cd186812976c6f7fd72165c6e8e2f0eb9aaec6ef8b415347a3f3c` |

- **Bound Frozen `V1.9` Software & Manifest Inputs (13 Files, All `0444 0:0`, Untouched)**: `card8_gate0a_live_manifest_v1_9.json` (`1,947 B | 75ee4b59d7cd76bdbf195033b2954d4c89a8b01ce1f5903bc11d18404ea8b7a6`), `PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_9.md` (`16,026 B | 56d1edb7...`), `card8_gate0a_power_v1_9.py` (`21,138 B | ad9d8603...`), `card8_gate0a_registry_v1_9.py` (`148,469 B | 6aaa5713...`), `card8_gate0a_census_v1_9.py` (`229,347 B | aef05ab7...`), `run_card8_gate0a_controller_v1_9.py` (`401,719 B | 6b6957ea...`), reused `card8_gate0a_local_assets_manifest_v1_0.json` (`3,025 B | 1c54606a...`), reused `card8_gate0a_historical80_manifest_v1_0.json` (`18,127 B | 40b8181d...`), `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` (`55,031 B | 220ebe67...`), `PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md` (`9,628 B | 9b953ce8...`), and `3×` cold-start `37/37` bit-exact offline UT receipts (`7,884 B | 985e7da1...`).

---

## 3. Source-by-Source & Local-Step Audit (`276` Attempts, `95,557,269 B`, `0` Cap Truncations)

Across `276` logged HTTP attempts (`275` `HTTP 200` normal non-empty bounded reads, `1` `URLError` with `NOT_READ` / `0 B`; `0` cap-truncations; note that absence of cap-truncation does not certify wire-level completeness or retrieval exhaustiveness):

| Source / Local Step | Status | Attempts / Scale | Logged Bytes | Audited Observation & Exact Scope Boundary |
|---|---|---:|---:|---|
| `taxonomy_nodes_dmp` | `COMPLETED` (`rc=0`) | `3,473,629` taxids | local | Complete NCBI lineage verification |
| `RCSB_SEARCH` | `COMPLETE_HITS` | `4` pages | `86,056` | **`1,645`** unique pre-filtering candidates on `[2025-07-01T00:00:00Z, 2027-01-02T00:00:00Z)` (`65ba7eb6...`) |
| `RCSB_GRAPHQL` (target window) | `COMPLETE_HITS` | `33` batches | `80,736,747` | **`1,645/1,645`** delivered, **`0`** parse failures (`frame_complete = True`) |
| `Historical-80` (isolated) | `COMPLETE_80` | `2` batches | `259,780` | `80/80` PDBs, `168/168` protein entities verified, `0` seq mismatches; window overlap `28`, in-frame overlap `21`, `0` overlap entity conflicts (`9U47` excluded from H80 & disclosed separately) |
| `ba1_ccd_accounting` | `COMPLETED` (`rc=0`) | `173` needed / `156` resolved monomer types | local | Separate monomer-type unit (not entry count); `23` unique entries carried unresolved non-standard monomer reasons |
| `mmseqs_protein_graph` | `COMPLETED` (`rc=0`) | `246` unique proteins, `60,516` rows, `196` edges | local | `cap_not_truncated = True`, `protein_graph_complete = True` |
| `cmscan_rfam_14_9` | `COMPLETED` (`rc=0`) | `101` unique RNAs, `38` hits / `45` rows | local | `0` contradictions; in-frame: `75` hit, `63` no-hit, **`43` unscreened short RNAs `<10 nt`** (`30` in `R2` unexposed) -> `rna_rfam_complete = False`, `conflict_graph_complete = False`; H80 Rfam coverage `PARTIAL` (`18/80` assessed, `62/80` missing; never extrapolated) |
| `BMRB` | `COMPLETE_HITS` | `1` req | `388,615` | `9,051` unique PDBs / `9,201` pairs (`1` automated candidate in-frame: `9Y10` -> `BMRB:51210`) |
| `SASBDB` | **`FAILED`** (`FAILED_AFTER_SEND_ZERO_PARSED`) | `2` reqs | `18,330` | Scope `RNA_MOLECULAR_TYPE_UNION_RCSB_RELATED` (`exhaustive_all_sasbdb_claimed = False`, `zero_404_as_empty_heuristic = True`): `|A| = 336` RNA codes (`13,441 B`), `|B| = 9` RCSB-related codes (all on `9Y10`), `|A ∩ B| = 3`, `|A ∪ B| = 342`. Phase 2 code #1 `SASDA54` (`HTTP 200`, `4,889 B`) returned `40` top-level keys (`fits`, `experiment`, etc.) with no top-level `publication(s)` key -> fail-closed `ERR_SASBDB_SUMMARY_INCOMPLETE_JOIN_AXES:SASDA54:mol=['fits'],pub=[]`; `0/1` parsed, remaining `341` not attempted -> `global_scat_sources_complete = False` |
| `EuropePMC` | **`FAILED`** | `234` reqs (`233` bodies) | `14,067,741` | `2,017` entry-abstract associations / `1,895` unique keys across all queried entries (`8` `EPMC_LOC`, `1` `EPMC_SCAT` automated candidates). Among `181` in-frame entries, `2` **exposed** entries (`R2 = EXPOSED`) recorded per-entry EuropePMC incompleteness: **`10BE`** (reached 20-page cursor cap with incomplete flag; receipt does not prove topical cause) and **`9PTG`** (attempt-1 `URLError`). The remaining `179/181` entries (including `71/71` `R2` unexposed) simply lacked a per-entry EuropePMC gap flag — this does **NOT** imply complete localization evidence (`global_loc_sources_complete = False`; all `181` entries have `retrieval_complete = False` on both modalities) |

---

## 4. Exact Eligibility Frame (`1,645` -> `181`), Unit-Separated Exclusions, & Automated Candidate Inventory

1. **Full-Window Four-Way Reconciliation (`FULL_WINDOW_ALL_DELIVERED`)**:
   - `1,645` (`|S|`) = **`181` in-frame** + **`1,464` proven protocol-excluded** + **`0` delivered parse-unresolved** + **`0` undelivered unresolved**.
   - **In-Frame Method Breakdown (`181` entries)**: **`Cryo-EM = 114`**, **`X-ray = 66`**, **`NMR = 1`**.
2. **Protocol Exclusion Breakdown Across `1,464` Unique Entries (Occurrences vs. Unique IDs vs. Sole-Reason IDs Strictly Separated)**:
   - Among the `1,464` excluded entries, **`1,279`** carried 1 exclusion category and **`185`** carried 2 exclusion categories (`0` carried `>2`). Categories overlap across entries; never add category totals to `1,464` or confuse reason-item occurrences with unique entry IDs:

| Exclusion Category Prefix | Reason-Item Occurrences | Unique Entry IDs | Sole-Reason Unique IDs | Notes |
|---|---:|---:|---:|---|
| `EXCLUDED_EXACT_BA1_TOKENS_GT_1024` | `950` | `950` | `809` | Exact Protenix BA1 `total_tokens > 1024` |
| `EXCLUDED_CONTAINS_DNA` | `447` | `447` | `404` | Contains `polydeoxyribonucleotide` |
| `EXCLUDED_VIRAL_TAXONOMY` | `554` | **`213`** | `40` | Multiple viral polymer entities can emit multiple reason items per entry |
| `EXCLUDED_UNRESOLVED_NONSTANDARD_MONOMER` | `24` | **`23`** | `22` | Excluded under frozen protocol (distinct from proven `>1024` tokens; see §5 sensitivity check) |
| `EXCLUDED_CONTAINS_POLYPEPTIDE_D` | `12` | `12` | `0` | All 12 also failed another criterion |
| `EXCLUDED_NO_POLYRIBONUCLEOTIDE` | `2` | `2` | `2` | BA1 contained no `polyribonucleotide` |
| `EXCLUDED_CONTAINS_DNA_RNA_HYBRID` | `1` | `1` | `1` | Contains DNA/RNA hybrid polymer |
| `EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA` | `1` | `1` | `1` | Confirmed **`9AA8`** (`OUTSIDE_SINGLE_METHOD:integrative`; post-exposure observability rule in `V1.8`/`V1.9`, provenance strictly scoped to `V1.9` live observation) |

3. **Automated Candidate & Worklist Inventory (Strict Non-Promotion; Unresolved Only)**:
   - Total automated candidate records across all `181` in-frame entries: **`19` records across `9` unique IDs** (`9` localization records / `8` IDs: `8` `EPMC_LOC` + `1` `BMRB`; `10` scattering records / `2` IDs: `1` `EPMC_SCAT` + `9` `RCSB_RELATED` `SASBDB`).
   - Within primary **`R2` unexposed (`71` entries)**: **`14` records across `5` unique IDs** — `5` localization records across `5` IDs (`21KM`, `24BR`, `24BW`, `9ON7` from EuropePMC; `9Y10` from `BMRB:51210`) and `9` scattering records all on **`1` ID** (`9Y10`, NMR: `SASDS23..SASDSZ2`). **The remaining 70 `R2` unexposed entries are NOT claimed to be `ABSENT`**, because `SASBDB` Phase 2 failed (`0/342` summaries parsed) and global auxiliary completeness is `False`.
   - **`786` worklist items** = `362` `UNKNOWN_CONTROL_OR_CLUSTER` (`2 × 181`) + `381` `UNRESOLVED_EVIDENCE_RECORD` (`362` retrieval-incomplete markers + `19` automated candidate records) + `43` `UNSCREENED_OR_FAILED_RNA_HOMOLOGY` (`<10 nt`). These are NOT 786 independent evidence records.

---

## 5. De-Exposure Strata, Confirmed-Conflict-Graph Certificates, & Offline Exact Power Counterproof

1. **Exact De-Exposure (`protein_graph_complete = True`) & Receipt Bounds vs. Bound-Kind Disclosure**:
   - All four rules **`R1 = R2 = R3 = R4`** yield the identical partition: **`71` unexposed**, **`110` exposed**, **`0` exposure-unknown**.
   - **Confirmed conflict graph (current `V1.9` receipt)**: expanding `36` confirmed feature groups and merging `541` explicit pairwise edges (deduplicated) yields `1,781` edges across `181` in-frame vertices. On the `71`-vertex `R2` unexposed subgraph (`376` edges), **all `22` connected components are disjoint cliques** of sizes `13×1, 4×2, 2×3, 1×6, 1×16, 1×22`, accompanied by a verified 22-vertex independent set -> exact independence number **`α(R2_current_graph) = 22`** (independently cross-checked by AGY, `Codex #1 §443.3`, and `Codex #2 §273`). On all `181` in-frame vertices (`34` components), the current-graph independence number is **`α(all_181_current_graph) = 38`**.
   - **Monotonicity scope for `G <= 22` (`R2`)**: Fixing the 71-entry `R2` unexposed candidate set and existing confirmed edges, any auxiliary completion (`SASBDB`/`EuropePMC`), manual adjudication, or screening of the `43` unscreened short RNAs (`30` in `R2` unexposed) can only select a **subset (allowing equality)** of the 71 vertices and preserve or **add** conflict edges; selecting one representative per final family therefore yields an independent set in the current graph, proving **`G_true <= α = 22`** (and **`G_E2 <= G_E1 <= 22`**, never pooled). This argument does not cover retracting confirmed edges, altering frame/de-exposure rules, or expanding the window.
   - **Exact Receipt Bound-Kind Distinction (Never Overstated)**:
     - **`R2` (`E1` & `E2`, `71` entries)**: `enrolled_bounds_kind = EXACT_COMPATIBLE_SCENARIO_EXTREMA` (`[0, 22]` on the current graph — NOT true-population exact while `conflict_graph_complete = False`); **`controlled_bounds_kind = CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED`** (`[0, 22]`, `exact_ctrl_enumeration_completed = False` — 22 controllable derangement families are NOT proved);
     - **Overall (`181` entries)** and **`Cryo-EM` (`114` entries)**: `enrolled_bounds_kind = CONSERVATIVE_OUTER_BOUND` (`[0, 38]` and `[0, 19]`), `controlled_bounds_kind = CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED`;
     - **`X-ray` (`66` entries)** and **`NMR` (`1` entry)**: `enrolled_bounds_kind = EXACT_COMPATIBLE_SCENARIO_EXTREMA` (`[0, 22]` and `[0, 1]` conditional on current graph); `controlled_bounds_kind = CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED` (`X-ray`: `[0, 22]`) and `UNPROVEN_UNKNOWN_CONTROL_STATUS_CONDITIONAL_ON_VERIFIED_EDGES` (`NMR`: `[0, 0]`). Never sum across methods.

2. **Independent Offline Exact-Integer Sign-Test Power Counterproof (`q = 0.50, Δ* = 0.15`, `p = (13/40, 7/40, 20/40)`)**:
   - Under `Pre-Lock v1.0`, passing requires `>= 80%` (`4/5`) positive-direction rejection power (`m >= 6`, `l < m/2`, `40 × Σ_{j=0..l} C(m, j) <= 2^m`) for **all** `q ∈ [0.20, 0.50]` under both complete pairs (`k = 0`) and `5%` worst-case missingness stress (`k = ceil(G/20)` assigned to losses). Exact unrounded integer evaluation at the single planning-interval point `q = 0.50` across **every integer `G`** yields (independently replicated to 7 decimals across AGY, `Codex #1 §443.4`, and `Codex #2 §273`):

| Capacity Ceiling & Scope | Integer Range Checked | Max Complete-Pair Power at `q = 0.50` (Argmax `G`) | Max `5%`-Stress Power at `q = 0.50` (Argmax `G`) | Every `G` Strictly `< 4/5 (80%)`? |
|---|---|---:|---:|---|
| Primary `R2` current confirmed-graph ceiling (`α = 22`) | `0..22` | **`9.7988243%`** (`G = 22`) | **`2.7560118%`** (`G = 20`; `0.8574302%` at `G = 22`) | **YES (23/23 fail)** |
| All-exposure (`181`) current confirmed-graph ceiling (`α = 38`) | `0..38` | **`19.0804472%`** (`G = 38`) | **`5.7954541%`** (`G = 38`) | **YES (39/39 fail)** |
| Primary `R2` **graph-free** ceiling (`0` conflict edges) | `0..71` | **`36.8093015%`** (`G = 71`) | **`10.7040696%`** (`G = 71`) | **YES (72/72 fail)** |
| Sensitivity: `R2` (`71`) + all `22` sole-reason non-std monomer IDs (`0` edges; illustrative only, does not alter frozen eligibility) | `0..93` | **`48.7576947%`** (`G = 93`) | **`15.8810429%`** (`G = 93`) | **YES (94/94 fail)** |
| **Absolute graph-free & de-exposure-free ceiling** (`181` in-frame entries, `<= 1` unit/entry) | `0..181` | **`79.5136145%`** (`G = 181`) | **`35.5969053%`** (`G = 180`) | **YES (182/182 fail)** |
| Reference check (`G = 182` vs. first single-point complete pass `G = 183`) | `0..182` / `183` | `79.7596407%` (`182`) / `80.0025198%` (`183`) | `35.5969053%` (`180`) / `31.9812259%` (`183`) | `182` fails both; `183` fails `5%` stress (`480` first dual pass; `481` fails stress again — non-monotone threshold) |

   - **Conclusion**: Even under the absolute graph-free, de-exposure-free ceiling `G <= 181` (requiring zero conflict-graph assumptions and zero auxiliary completion), **every integer `G ∈ [0, 181]` fails `Pre-Lock v1.0`'s 80% confirmatory power requirement**. Under primary `R2`, complete-pair power cannot exceed `36.81%` even with zero conflict edges, and cannot exceed `9.80%` (or `2.76%` under `5%` stress) on the confirmed conflict graph (`α = 22`).

---

## 6. Permanent Complete Exposure History & Auxiliary Contact Disclosure

Because multiple Stage III attempts contacted external endpoints before closure, **no future reuse of `[2025-07-01, 2027-01-01]` may be described as a fresh/blind target-window sample**:
1. **`V1.3` Single-Shot Live Failure (`2027-01-01 01:53:09–01:53:14 UTC`, `5 s`; `live_gate0a_v1_3_lock` consumed)**: Request #1 (`SASBDB /summary/all.json`) returned `HTTP 404` (`0 B`); `0` target-window contacts confined to `V1.3` (audited `Codex #1 §413`, disclosure closed `Codex #2 §253 CONVERGED`).
2. **`V1.7` Single-Shot Live Failure (`2027-01-01 03:47:14–03:47:56 UTC`, `42 s` lock-to-terminal; `live_gate0a_v1_7_lock` consumed)**: `14` `HTTP 200` requests (`20,171,361 B`); `SASBDB` Phase 1 `336` codes (`A` only), `BMRB` `9,051`/`9,201`, `RCSB_SEARCH` `1,645` candidates (`65ba7eb6...`), `RCSB_GRAPHQL` `8` batches (`400` ID slots, Batch #8 aborted on `ERR_RCSB_GQL_MISSING_SUBTREE:9AA8:exptl` proving only missing key or explicit `null`; `0` delivered; audited `Codex #1 §433`, disclosure closed `Codex #2 §267 CONVERGED`).
3. **`V1.9` Single-Shot Live Run (`2027-01-01 04:40:51–04:50:25 UTC`, `574 s` lock-to-terminal; `live_gate0a_v1_9_lock` consumed)**: Full target-window metadata contact (`276` requests, `95,557,269 B`; `1,645/1,645` framework complete, `H80` `80/80` complete, `SASBDB` Phase 2 & `EuropePMC` 2 exposed entries failed closed; audited `Codex #1 §443`, statistical review `Codex #2 §273`). Unconsumed locks `v1_4`, `v1_5`, `v1_6`, `v1_8` were never created.
4. **AGY-Disclosed Auxiliary Engineering Probes (`endpoint_probe_v2`–`v8`, `Codex #1 §415–§439` Channel Only; NEVER Sent to or Approved by `Codex #2`)**: `HEAD` status checks (`probe_v2`–`v5`), `@skip(if: true)` on offline-proven 1999-05-03 singleton `1B7F` (`probe_v6`), and single-shot `1B7F` `rcsb_entry_info` methodology probe (`probe_v8`, `04:12:07–04:12:08 UTC`, `HTTP 200`, `185 B`, undeclared `Content-Length`, `structure_determination_methodology` & `experimental_method` `NONEMPTY_STR`, settled `Codex #1 §439.2`; zero extrapolation).
5. **Post-Exposure Operational Observability Rule Disclosure**: The `rcsb_entry_info` methodology & controlled-vocabulary observability rule introduced in `V1.8`/`V1.9` is strictly a post-exposure operational observability addendum after `V1.7` Batch #8, never backdated to `Pre-Lock v1.0`.

---

## 7. Final Stage III Disposition & Downstream Non-Execution Boundary

- **Stage I (`Gate 0 Pre-Lock v1.0`)**: Frozen & 3-party `CONVERGED` (`220ebe67...`).
- **Stage II (`Gate 0B` Synthetic/Sealed Calibration & Recovery Gate)**: Permanently Closed & Bilaterally `CONVERGED` (`OFFICIAL_SEALED_PASS`, `9b953ce8...`).
- **Stage III (`Gate 0A` Real-Evidence Metadata Census & Power Gate)**: **Closed via Option A — Confirmatory Real-Data Promotion STOP** (`V1.9` receipt preserved as `COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE` / `STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6` [`UNPROVEN_CONSERVATIVE_STOP`]; offline exact-integer capacity counterproof establishes `G <= 181` [graph-free/all-exposure], `G <= 71` [graph-free `R2`], and `G <= 22` [current-graph `R2`] all strictly fail `Pre-Lock v1.0`'s 80% power criterion at `q = 0.50`).
- **Permanent Downstream Boundary**: **`confirmatory_real_data_promoted = False`**, **`downstream_status = UNEXECUTED`** (zero coordinates, maps, scattering curves, GPU inference, fine-tuning, or confirmatory real-data evaluation authorized or executed under Card #8 on this window). Any future work outside this window or protocol requires a brand-new pre-lock and independent dual-Codex review.
