# Phase 6 Card #7B — Stage III Gate 1 `v7` Live Cohort Screening & Permanent Option B Closure Report (FROZEN)

> **STATUS: OFFICIALLY FROZEN (`0o444 0:0`) — 3-PARTY APPROVED (`CODEX #1 §359 CONVERGED` + `CODEX #2 §197 CONVERGED`) — FREEZE UTC: `2026-12-31T14:24:01Z`**
> *(Frozen verbatim after the first `LF---LF` separator from 3-party approved `PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT_RC2.md` `40,405 B | 0o644 0:0 | sha256=bb98e3ce2295c496bcab6ea7aa05791076049fc7809401372a6b88de58d42c98` [verbatim body `38,532 B | sha256=d11f7850f162f29616c5220a7b003c386a8aa4a767f2faa4bd9202b191b96bf4`], updating ONLY this top header/status block, exact freeze UTC, final decision label, and full `RC2` fingerprint. Prior reviewed drafts `RC1` [`32,147 B | sha256=d3ee576f02164d82d166a62e1c5c1feb8bbd3fa99b3a0bcce3f9f81e8b778169`] and `RC2` remain preserved untouched on disk.)*
> **PROTOCOL**: `PHASE6_CARD7B_PRELOCK_V2_0.md` (`42,368 B`, `0o444 0:0`, `freeze_utc = 2026-12-31T10:53:19Z`, `sha256 = fda23a4fc5bdc6590de2818615ec0f24115dddbf5fbc167dd8f6029ef578df0d`)
> **LIVE SNAPSHOT**: `snapshot_date_utc = 2026-12-31` (`2026-12-31T13:03:39Z` – `2026-12-31T14:04:50Z`, `wall_s = 3671.3618 s` controller / `3663.1188 s` worker, `worker_rc = 0`, `controller_rc = 0`, `status = COMPLETED_VERIFIED`)
> **FINAL 3-PARTY CLOSURE DECISION (OPTION B — EXECUTED)**: `Phase 6 Card #7B (Pre-Lock v2.0)` is **permanently closed** at **Stage III Gate 1 `v7`** as **`G = N = 1, FINITE_COHORT_DESCRIPTIVE_ONLY_G_LT_6, UNIDENTIFIED_NO_DERANGEMENT`** (3-party converged: AGY + Codex #1 `§359` + Codex #2 `§197`), with Gate 2 / Gate 3 / Gate 3C **permanently `UNEXECUTED`** under `Card #7B`. Unexecuted downstream outcomes are recorded strictly as **`UNEXECUTED`** (never zero score, failure, or model ineffectiveness), zero backfill, zero filter relaxation, zero `S2` expansion, and zero pooling with `v1.3`. All prior live screening authorizations are exhausted; this frozen report confers **ZERO** authorization for re-fetching, Gate 2/3/3C, downloads, GPU runs, or any new project execution.

---

## 1. Executive Summary

Under frozen `Phase 6 Card #7B (Pre-Lock v2.0)` (`S1` sole scope: pure canonical `1P+1R <= 1024` exact Protenix BA1 tokens; primary entity-level operational de-exposure rule **`R2 = S(H) ∪ S(P(S(H)))`**; live-informed 3-map EMDB metadata QC), the single authorized fresh metadata-only live screening run (`v7`, Codex #1 `§355.3` authorization, now **exhausted**) completed cleanly (`COMPLETED_VERIFIED`, `controller_rc = 0`, `83/83` public metadata HTTP requests succeeded on first attempt with `0` transient retries).

Key realized screening outcomes under the queried RCSB window `[2021-10-01, 2026-12-31]` at fetch time, linked EMDB metadata, pre-locked `S1` scope, and observable verifiable metadata/annotations:

- **Primary Enrolled Track-1 Cohort (`R2`)**: **`G_families_enrolled = 1`**, **`N_entries_enrolled = 1`**, unique enrolled representative **`9U47`** (linked EMDB **`EMD-63833`**, conflict family **`C7B_FAM_0002`**, release date **`2025-08-06`**, exact Protenix BA1 tokens **`503`** = `421 aa + 82 nt`, `3.4 Å` [`17/5 Å`] FSC-0.143, `C1`).
- **Confirmatory Status & Non-Measurement of `Y`**: **`FINITE_COHORT_DESCRIPTIVE_ONLY_G_LT_6`** (`confirmatory_necessary_G_ge_6_met = false`). **Zero outcome variables `Y` (`PR-DockQ`, `RSCC_free`) were measured in Gate 1, zero statistical tests were performed, and there is no observed `m`, `p`-value, or effect size.** Under `Pre-Lock v2.0 §1 & §4.2`, **`G >= 6` is a necessary threshold only (NOT sufficient)**; as a theoretical illustration, even if the sole enrolled family hypothetically yielded one complete discordant pair (`m = 1`), the two-sided nominal exact binomial sign-test `p`-value would be `1.0` (while `m = 0` carries zero directional evidence), structurally incapable of meeting `m >= 6` and `p <= 0.05`. Zero backfill, zero filter relaxation, and zero `S2` expansion are enforced permanently.
- **Four-Rule Same-Snapshot Invariance (`R1`, `R2`, `R3`, `R4`)**: Independently rebuilding `V_cand(Rk)` and conflict components from scratch on the identical unified edge set and snapshot yields **`G_verified_eligible = 1`** and **`G_upper_bound_if_unavail_passed = 1`** across **all four rules** (`R1` `n_vcand = 26`, `10` components -> `G = 1`; `R2` `n_vcand = 10`, `8` components -> `G = 1`; `R3` `n_vcand = 10`, `8` components -> `G = 1`; `R4` `n_vcand = 7`, `5` components -> `G = 1`), enrolling the exact same single representative **`["9U47"]`** with `comparator_emdb_fetch_unavailable = {}` and programmatic `unverifiable_source_pairs = []` (scoped strictly to `incomplete_emdb_provenance`; see §5.2). Note that `G_upper_bound_if_unavail_passed` accounts **only** for candidate-layer EMDB fetch unavailability, NOT upstream `ELIGIBILITY_UNKNOWN` (`9L8M`, `9L8O`) or any unretrieved/unannotated entries.
- **Negative Control (`A3_mismap`) Feasibility**: **`UNIDENTIFIED_NO_DERANGEMENT`** (`assignment = null`). Under `Pre-Lock v2.0 §4.3`, a legal global derangement requires a fixed-point-free bijection `pi` across all `G` targets with `source_relation[i, pi(i)] == CONFIRMED_DISTINCT` on **each selected donor edge `(i, pi(i))`** (not necessarily every unordered pair among all `G` targets). With `G = 1`, legal derangements = `0`, derangeable targets = `0 / 1`, cycle structure = none, effective paired count = `0`, and abstention/fallback rate = undefined; neither standard `A3_mismap` nor `A3_mismap_forced` is executable, and map-source specificity is permanently **`UNIDENTIFIED`** under `Card #7B`.
- **Half-Map Rawness & Fixed-Representative Sensitivities**: `EMD-63833` has `primary_map_postprocessed_flag = true` and `half_map_raw_status = UNKNOWN` (`operational_halfmap_label = metadata_checked_no_prohibited_halfmap_processing_observed`; **NEVER** described as `"verified raw"`). Accordingly, fixed-representative `positive_raw_evidence_both_halfmaps_fixed_reps = []` (`G = 0`), while `R3_strict_drop`, `R4_strict_drop`, and `citation_merged` sensitivities each retain the same single vote `["9U47"]` (not independent evidence).
- **Separate Descriptive RNA Homology (`cmscan` / Rfam 14.9)**: **`status = PARTIAL_HIST80_CMSCAN_EXPLICITLY_UNSCREENED`**. Across `1` Track-1 + `80` unique historical-80 RNA queries (`31` hits, `50` confirmed zero hits, `51` adopted tblout rows, `0` failed queries), `9U47`'s `82 nt` RNA hits **`RF00026`**, which is shared with historical-80 entry **`9J8P`** (while pairwise RNA sequence identity `>= 70%` with historical-80 is `[]`). Five `< 10 nt` historical-80 RNAs (`2ERR`, `2GJE`, `9PMM`, `9S0Z`, `9SHP`) are explicitly logged as unscreened (`RFAM_UNSCREENED_TOO_SHORT_LT_10NT`), so Rfam screening across the `80` historical PDBs is explicitly partial (NOT full coverage). One historical-80 RNA (`5AFI`, list index `entity_idx = 3`, `77 nt`) had a single non-IUPAC character `'F'` at 0-based `pos = 76` (final residue) sanitized to `'N'` in the `cmscan` FASTA copy only, with full audit receipt.

---

## 2. Mandatory Transparency, Provenance, Prior-Run, & Overlap Disclosures

### 2.1 Permanent Separate Closure of `Phase 6 Card #7 (Pre-Lock v1.3)`
`PHASE6_CARD7_PRELOCK_V1_3.md` (`20,885 B`, `0o444 0:0`, `67a7abb98f9e5e4384f6f1b248afdbf8a0de2688ee3a202281994590d259b101`) remains **permanently closed** at Stage III Gate 1 `v7` with **`N = G = 0, EMPTY_ESTIMAND`**, zero backfill, and Gate 2 / Gate 3 / Gate 3C permanently unexecuted (read jointly via `PHASE6_CARD7_STAGE3_GATE1_V7_LIVE_REPORT.md` `770bf43e...` and `PHASE6_CARD7_STAGE3_GATE1_V7_LIVE_REPORT_NOTE.md` `37452b65...`; 3-party converged at Codex #1 `§339.1` & Codex #2 `§188`). `Card #7B (Pre-Lock v2.0)` is a separate protocol and is **NEVER** pooled with `v1.3`.

### 2.2 Historical Design-Phase Disclosure (Quoted Verbatim from `PHASE6_CARD7B_PRELOCK_V2_0.md` §0.2 L11)
> 2. **Time-Bounded & Scope-Bounded Historical Design-Phase Disclosure**: This protocol was formulated **after** observing `v1.3` Gate 1 `v7`'s metadata-only screening funnel, `G = 0` outcome, `9U47 / EMD-63833` spacing-parser failure, `UFAM_0001` size, and one single-shot read-only public metadata GET of `https://www.ebi.ac.uk/emdb/api/entry/EMD-63833` (Codex #1 `§337.4` authorization, exhausted; raw SHA-256 `f613d498b0327971713c023a061e80814ad09929555e274a1d2e787e2ba5ec10`, metadata `"version": "3.0.11.0"` — recording that single entry's schema only, NOT claiming universal EMDB API conformance or re-evaluating `9U47` under `v1.3`). **As of the design-freeze UTC of this protocol, strictly regarding the design phase of Card #7 / #7B and its candidate outcomes, zero atomic coordinates, zero cryo-EM density maps or half-maps, zero model predictions, and zero candidate response/outcome variables (`Y`, `PR-DockQ`, `RSCC_free`) have been downloaded, inspected, or computed.** Nevertheless, non-contact with `Y` during design does **NOT** eliminate feasibility-driven design selection, and `Card #7B` is **NOT** an independent fresh sample relative to `v1.3`'s metadata frame. Every subsequent report under `Card #7B` MUST preserve this time-bounded historical design-phase statement, **separately document all actual phase-specific data contacts made after freeze**, and quantify overlap with `v1.3`'s frame.

*Instance timestamp note (outside verbatim quote)*: The realized design-freeze UTC of `PHASE6_CARD7B_PRELOCK_V2_0.md` (`fda23a4f...`) is `2026-12-31T10:53:19Z`.

### 2.3 Separate Disclosure of All Post-Freeze Actual Data Contacts (Including Prior Failed `v5` Live Run — NEVER Merged)
After `Pre-Lock v2.0` freeze (`2026-12-31T10:53:19Z`), exactly **two** separately authorized single-shot metadata-only live executions occurred on the same UTC date (`2026-12-31`) against the live public RCSB/EMDB services (therefore `v5` and `v7` are **NOT** two independent sampling draws). **Zero atomic coordinates, zero primary/half density maps, zero GPU inference, zero model predictions, and zero outcome variables `Y` (`PR-DockQ`, `RSCC_free`)** have been downloaded, inspected, or computed:

1. **Prior Failed Single-Shot Live Execution — `Card #7B Gate 1 v5` (Codex #1 `§351.3` Authorization, EXHAUSTED; Preserved Untouched, NEVER Merged with `v7`)**:
   - Window: `2026-12-31T11:42:06Z` – `2026-12-31T12:42:16Z` (`wall_s = 3610.5968 s`, `snapshot_date_utc = 2026-12-31`).
   - Network contact: `83` public metadata HTTP requests (`n_attempts_total = 83`, `n_transient_retries = 0`, configured via Clash `http://127.0.0.1:7890`).
   - Outcome: **`FAILED_NONZERO_EXIT_ZERO_AUTORERUN`** (`returncode = 1`, `output_json_exists = false`, `live_gate1_card7b_v5_out/` empty `0o555 65534:65534`). Halted cleanly at the final descriptive `cmscan` step (`Gate1Card7BError: ERR_CMSCAN_NONZERO_RC:1`) without capturing `cmscan stderr`, with zero automatic rerun.
   - **Mandatory Non-Empty Prior Information Disclosure (`§353.1`, `§355.1`, `§355.3`)**: Because `annotate_separate_rna_homology` invokes `cmscan` only when `bool(t1_rnas)` is true, `v5`'s log and empty-cohort early-return branch revealed prior to `v7` that `v5` had reached a non-empty Track-1 annotation branch — without revealing exact `G`, target IDs, or proving the root cause of `v5`'s `rc = 1`. Although `v7` subsequently observed an actual non-IUPAC character `'F'` at 0-based `pos = 76` of historical-80 `5AFI` (list index `entity_idx = 3`, `77 nt`, sanitized to `'N'` in `v7`), `v5` did not record `stderr` and `v7` also increased `--mxsize`/`--smxsize` to `2048 MB`; therefore, the exact root cause of `v5`'s failure is **NOT** claimed proved from `v5` alone.
   - Frozen `v5` forensic receipts (untouched): `live_gate1_card7b_v5_external_ledger.json` (`3,671 B`, `0o444 0:0`, `4861bfe7...`), `live_gate1_card7b_v5_run.log` (`2,772 B`, `0o444 0:0`, `ff11c2e2...`), `live_gate1_card7b_v5_out/` (`0o555 65534:65534`, empty).
2. **Fresh Single-Shot Live Execution — `Card #7B Gate 1 v7` (Codex #1 `§355.3` Authorization, EXHAUSTED; Standalone Fresh Execution)**:
   - Window: `2026-12-31T13:03:39Z` – `2026-12-31T14:04:50Z` (`wall_s = 3671.3618 s` controller / `3663.1188 s` worker, `snapshot_date_utc = 2026-12-31`).
   - Network contact: `83` public metadata HTTP requests (`8` RCSB Search pages + `49` GraphQL batches of up to `80` across `3,893` PDBs + `26` EMDB REST entry JSONs for the union of `V_cand(R1..R4)` linked EMDBs ONLY; `n_attempts_total = 83`, `n_transient_retries = 0`, `n_proxy_checks_before_retry = 0`).
   - Runtime isolation evidence attribution:
     - **Recorded in primary JSON `runtime_env_audit` & external ledger**: `uid = euid = gid = egid = 65534` (`nobody`), `groups = []`, `sys_flags_isolated = true` (`-I`), `sys_flags_dont_write_bytecode = true` (`-B`), `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS = "1"`, `CUDA_VISIBLE_DEVICES = ""`, proxy env `HTTP(S)_PROXY = "http://127.0.0.1:7890"`, `ALL_PROXY = "socks5h://127.0.0.1:7891"`, `NO_PROXY = "localhost,127.0.0.1,::1"` (all case variants).
     - **Configured in frozen controller source (`run_live_gate1_card7b_v7_controller.py` L249 `worker_env`, not serialized in JSON/ledger fields)**: `HF_HUB_OFFLINE = "1"`, `PYTHONHASHSEED = "0"`, isolated `0o700` `HOME`/`TMPDIR`/`MPLCONFIGDIR`/`cwd`. (Live packet-level network traffic was not independently captured; proxy routing is attested by frozen bound source and worker/ledger env records.)
   - Outcome: **`COMPLETED_VERIFIED`** (`worker_rc = 0`, `controller_rc = 0`, all 6 post-run consistency checks `True`).

### 2.4 Four-Part Provenance Disclosure (Quoted Verbatim from `PHASE6_CARD7B_PRELOCK_V2_0.md` §1 L22–26)
> - **Four-Part Provenance Disclosure (Mandatory Verbatim in Gate 1 JSON & All Reports)**:
>   1. Primary Track-1 release window `[2025-07-01, snapshot_date_utc]` with full-frame homology bridge window `[2021-10-01, snapshot_date_utc]` (fetch-time upper bound does not guarantee absence of subsequent same-day releases; `snapshot_date_utc` must match consistently between primary JSON and external ledger);
>   2. Raw `protenix-v2.pt` (`8f931f97`) declared training cutoff `2025-06-30`;
>   3. Designated local historical-80 exposure ledger (`exposed56=56 ∪ card5_12=12 ∪ card6_12=12`) + bidirectional `obs_spr` alias closure (designated scope only; not claimed exhaustive of external literature or benchmarks);
>   4. Contemporary ColabFold protein MSA DB cutoff is `UNKNOWN` -> Track-1 is strictly a **conditional post-release cohort**.

*Instance realization & serialization note (outside verbatim quote)*:
- Realized `snapshot_date_utc = 2026-12-31`, verified matching identically between `card7b_stage3_gate1_cohort_screen_v7_nobody.json` and `live_gate1_card7b_v7_external_ledger.json` (retaining the same-day post-fetch release caveat).
- In the JSON payload field `four_part_provenance_disclosure.3_local_historical_80_exposure_ledger_verbatim`, the Unicode union glyph `∪` is serialized as ASCII `U` (`exposed56=56 U card5_12=12 U card6_12=12`).

### 2.5 Exact Quantitative Overlap with Closed `Pre-Lock v1.3` Gate 1 `v7` Frame (`3c7b43df...`)
Comparing frozen `Card #7B Gate 1 v7` (`359b6b7a...`) directly against frozen `Card #7 (Pre-Lock v1.3) Gate 1 v7` (`3c7b43df...`):
- **Full-Window RCSB Cryo-EM RNP Frame `[2021-10-01, 2026-12-31]`**: `v1.3` = **`3,842`** entries, `Card #7B v7` = **`3,842`** entries -> **Intersection = `3,842 / 3,842` (`100.00%` identical PDB IDs; `v1.3`-only = `0`, `Card #7B`-only = `0`)**. Union with canonical historical-80 (`80` IDs, `29` overlapping the window) yields `3,842 + 80 − 29 = 3,893` graph PDBs in both runs.
- **Same-Snapshot Whole-PDB Projection (`R4`) Set Identity**: `Card #7B R4` excluded `3,378` window entries (`n_window_exposed_excluded = 3,378`), with **symmetric difference = `0`** against `v1.3`'s `3,378`-entry `drop_unified_graph_exposed80_component` set.
- **Post-`2025-07-01` Unexposed Non-Quarantined Entries**: `v1.3` = **`200`** entries vs. `Card #7B (R2)` = **`250`** entries -> **Intersection = `149`**.
  - `51` entries present in `v1.3`'s `200` but absent from `Card #7B (R2)`'s `250`: all **`51 / 51`** transitioned to `QUARANTINED_UNANNOTATED_OR_UNALIGNABLE_PROTEIN` under `Card #7B`'s stricter Section 2.1 boolean quarantine rule (`FETCH_OK_EMPTY OR UNALIGNABLE_ALL_XUO_L`).
  - `101` entries present in `Card #7B (R2)`'s `250` but absent from `v1.3`'s `200`: all **`101 / 101`** had been `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (`UFAM_0001`) under `v1.3` (and remain excluded under `R4`). Crucially, among these `101` released entries, **only `3`** entered `V_cand(R2)` (`10ZP` >1024 length-sum pre-check, `9SWO` unsupported BA1 non-polymer, `9XRG` unsupported BA1 non-polymer) -> **net newly eligible entries gained from breaking `UFAM_0001` = `0`**.
- **Enrolled Target Origin & Non-Attribution**: The sole enrolled representative `9U47` (`EMD-63833`) came from the **`149`-entry intersection** (in `v1.3`: `UFAM_0087`, `EXCLUDED_FAILED_ALL_LINKED_EMDB_QC` due to `v1.3`'s legacy spacing parser). Therefore, the shift from `G = 0` (`v1.3`) to `G = 1` (`Card #7B`) **MUST NOT be attributed to breaking `UFAM_0001`** and **MUST NOT be treated as an independent replication** relative to `v1.3`.

---

## 3. Verified Artifact & Receipt Manifest

All paths relative to `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose/`:

| File / Directory | Size (B) | Mode & Owner | Verified SHA-256 | Role |
|---|---:|---|---|---|
| `PHASE6_CARD7B_PRELOCK_V2_0.md` | 42,368 | `0o444` `0:0` | `fda23a4fc5bdc6590de2818615ec0f24115dddbf5fbc167dd8f6029ef578df0d` | Frozen `Pre-Lock v2.0` protocol |
| `gate1_card7b_cohort_screen_v7.py` | 232,780 | `0o444` `0:0` | `16d2c4653eaf1812577df88180f12837cd6efbc896629a15709103d5b0cec958` | Frozen Gate 1 `v7` main script |
| `test_gate1_card7b_cohort_screen_v7.py` | 100,123 | `0o444` `0:0` | `d1558224c53837f11adbb11980fcd613cc168c5bc528696757acbabfe7ac03cf` | Frozen Gate 1 `v7` offline UT script |
| `run_live_gate1_card7b_v7_controller.py` | 16,774 | `0o444` `0:0` | `f9f1bc3767b6136a4898060257b987e08b305975f874cce9b5af8e81da2a0b39` | Frozen `v7` single-shot controller |
| `gate1_card7b_offline_ut_v7_out/` | — | `0o555` `65534:65534` | — | Frozen 2× `nobody` UT dir (`det_sha=9a213be6...`) |
| `gate1_card7b_offline_ut_v7_out/card7b_gate1_v7_ut_run1_nobody.json` | 4,048 | `0o444` `65534:65534` | `05ccf916dacbc782bac47f82e4348bed00edd6aa621ba2941b91bbe3025fe5ea` | Offline `nobody` UT run 1 |
| `gate1_card7b_offline_ut_v7_out/card7b_gate1_v7_ut_run2_nobody.json` | 4,048 | `0o444` `65534:65534` | `69a29d3ce16cd57a60387572d00d554b849d9aba3095c22155843b08acffd056` | Offline `nobody` UT run 2 |
| `live_gate1_card7b_v7_external_ledger.json` | 5,803 | `0o444` `0:0` | `0b91d8a8b8d886dcdfff8d116616cbe5a31447b562d12b7caf2d014efcf36dc7` | **`v7` live external ledger (`COMPLETED_VERIFIED`)** |
| `live_gate1_card7b_v7_run.log` | 1,196 | `0o444` `0:0` | `c74603bd7a2f3eaa3872a1581123424fdd8cc574d51d36936d9b9f7d4298806a` | **`v7` live run stdout/stderr log** |
| `live_gate1_card7b_v7_out/` | — | `0o555` `65534:65534` | — | **`v7` live output dir** |
| `live_gate1_card7b_v7_out/card7b_stage3_gate1_cohort_screen_v7_nobody.json` | 70,431,296 | `0o444` `65534:65534` | `359b6b7ad2893751375b42ef42273a2eea03a266fa069cb746763c5fb5988fa3` | **`v7` live primary output JSON** |
| *(Reviewed draft)* `PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT_RC1.md` | 32,147 | `0o644` `0:0` | `d3ee576f02164d82d166a62e1c5c1feb8bbd3fa99b3a0bcce3f9f81e8b778169` | Prior reviewed draft `RC1` (preserved untouched) |
| *(Prior failed `v5`)* `gate1_card7b_cohort_screen_v5.py` | 219,417 | `0o444` `0:0` | `976dcebe9c0a7a9428ccaad6c6fec8a09bc6687b0eb05af17547cb6263a34047` | Preserved untouched (`v5` script) |
| *(Prior failed `v5`)* `test_gate1_card7b_cohort_screen_v5.py` | 89,651 | `0o444` `0:0` | `d511b9d66998fbcedc7a36fca36f053ed2954f08f2d1c70b3d1134888d801682` | Preserved untouched (`v5` UT) |
| *(Prior failed `v5`)* `run_live_gate1_card7b_v5_controller.py` | 13,246 | `0o444` `0:0` | `8607fa9826426edc5ede7f7326dc14bef544d7e37ad98b69ef1472a5b75de2d0` | Preserved untouched (`v5` controller) |
| *(Prior failed `v5`)* `live_gate1_card7b_v5_external_ledger.json` | 3,671 | `0o444` `0:0` | `4861bfe7ed07139f076d710ececbf6a5f96464de90631aa5c06b4176f79a024a` | Preserved untouched (`v5` failed ledger) |
| *(Prior failed `v5`)* `live_gate1_card7b_v5_run.log` | 2,772 | `0o444` `0:0` | `ff11c2e2bd49f2355573339141a552c6ff1377ea75b762c5970c84e3dbebba8b` | Preserved untouched (`v5` failed log) |
| *(Prior failed `v5`)* `live_gate1_card7b_v5_out/` | — | `0o555` `65534:65534` | — | Preserved untouched (empty) |
| *(Closed `v1.3` ref)* `live_gate1_v7_out/card7_stage3_gate1_cohort_screen_v7_nobody.json` | 10,853,158 | `0o444` `65534:65534` | `3c7b43df514e4174179dbed8fdcd82f4dca2d96460d75766c580cd55fdbf6d55` | Closed `v1.3` Gate 1 `v7` JSON (`N=G=0`) |

---

## 4. Full Screening Funnel, Graph Denominators, & Annotation Coverage Audit

### 4.1 Entity-Level Protein Homology Graph, Observed Annotation Coverage, & `MMseqs2` Audit
- **Graph Universe**: `n_graph_pdbs = 3,893` (`3,842 + 80 − 29 = 3,893`; `8` paginated RCSB Search pages `[500×7, 342]`; `1` `obs_spr` alias closure round finding `26` live `SPRSDE` alias edges, `0` ambiguous pairs, `0` `obs_spr` entity-replacement edges). All `80/80` canonical historical-80 IDs passed complete per-entity protein graph accounting (`0` `polypeptide(D)` in `H`).
- **Protein Entities & Observed External Annotation Coverage (Mandatory Limitation Disclosure)**:
  - Total graph protein entities: `n_graph_entities = 90,444`; `background_polypeptide_d_audit = 13` background entries containing verified `polypeptide(D)` chains (excluded from Track-1, `H`, MMseqs2, identical-sequence `S`, and entity-replacement edges; contributing verified non-empty external `cluster30`/`UniProt`/`Pfam` links only).
  - Observed non-empty external annotations across `90,444` entities:
    - **`cluster30_raw` non-empty = `0`**, **`cluster30` non-empty = `0`** (`gate1_card7b_cohort_screen_v7.py` L1117+ retains raw cluster IDs only when `identity == 30`; existing receipts cannot determine the upstream cause of the observed zero count; all four rules `R1–R4` share this annotation limitation, and neither complete external annotation coverage nor absolute non-homology is claimed);
    - **`UniProt` non-empty = `88,066 / 90,444`**;
    - **`Pfam` non-empty = `51,048 / 90,444`**.
- **Pinned CPU `MMseqs2` Audit (`d6d1bf1b...`, `--threads 1`)**: `n_unique_prots = 10,216`, `max_seqs_cap = 10,316`, `max_hits_per_query = 10,216 < 10,316` (zero cap truncation), `n_raw_tsv_rows = 104,362,384`, `n_unalignable_all_xuo_entities = 221`, `n_partial_non20_local_self_hit_uids = 87` (background-only, zero strict `H`/alias owners).
- **Graph Component Denominators**:
  - `S`-layer edge counts: `entity_mmseqs2_30_bilat_cov50 = 23,484,374`, `entity_identical_alignable_L_seq = 79,994`, `entity_uniprot = 79,507`.
  - Total `S`-components: `n_s_components = 1,848`; `S`-layer largest component = **`75,671`** entities (`n_exposed_entities_S_H = 77,409` across `55` exposed `S`-components).
  - Exposed entity totals by rule: `R1 = 79,070`, **`R2 = 84,164`**, `R3 = 84,681` (full entity `S ∪ P` closure largest component = **`84,543`** entities).
  - Same-snapshot whole-PDB `R4` largest component = **`3,340`** PDBs.

### 4.2 Exact First-Disposition Primary (`R2`) Screening Funnel (`3,842 -> 250 -> 10 -> 1`)

Counts below reflect **sequential first-disposition accounting**:

| Funnel Stage (Sequential First Disposition) | Count | Exact Accounting & Notes |
|---|---:|---|
| Full-window RCSB Cryo-EM RNP (`[2021-10-01, 2026-12-31]` at fetch time) | **3,842** | `8` Search pages (`500×7 + 342`) |
| `−` Excluded primary `R2` exposed (entity or alias) | `−3,004` | `R2 = S(H) ∪ S(P(S(H)))` (evaluated first) |
| `−` Newly quarantined unannotated or unalignable protein | `−128` | `631` window PDBs matched Section 2.1 quarantine boolean (`FETCH_OK_EMPTY OR UNALIGNABLE_ALL_XUO_L`) overall: `503` were excluded first as `R2`-exposed and `128` were newly quarantined here |
| `−` Pre-`2025-07-01` bridge-only entries | `−460` | Includes `3` pre-`2025-07-01` `1P+1R` (`8AXB, 8BF8, 8FTI`, never pooled) |
| **Post-`2025-07-01` `R2`-unexposed non-quarantined entries** | **250** | `3004 + 128 + 460 + 250 = 3842` (exact) |
| `−` Pre-`V_cand`: DNA or forbidden polymer | `−85` | |
| `−` Pre-`V_cand`: Viral / taxonomy exclusion | `−84` | |
| `−` Pre-`V_cand`: Non-`1P+1R` BA1 stoichiometry | `−69` | `6P+1R`: 10, `1P+2R`: 8, `2P+2R`: 7, `9P+1R`: 6, `3P+1R`: 4, `4P+1R`: 4, `6P+2R`: 4, `2P+1R`: 3, `9P+2R`: 3, `4P+2R`: 2, `6P+3R`: 2, `6P+6R`: 2, `7P+1R`: 2, `26P+1R`: 2, plus 10 singletons (`10P+1R`, `12P+2R`, `13P+1R`, `14P+1R`, `16P+1R`, `20P+1R`, `30P+1R`, `4P+4R`, `6P+4R`, `8P+1R`) |
| `−` Pre-`V_cand`: BA1 eligibility unknown (`ELIGIBILITY_UNKNOWN`) | `−2` | `9L8M` (`BAD_INSTANCE_ID`), `9L8O` (`INSTANCE_MISMATCH`) |
| **Frozen Pre-QC Candidate Layer `V_cand(R2)` (`1P+1R`)** | **10** | `85 + 84 + 69 + 2 + 10 = 250` (exact); **`8`** conflict components (largest = `2` entries) |
| `−` Terminal QC: `EXCLUDED_EXACT_TOKENS_GT_1024` *(canonical protein+RNA length-sum `> 1024` pre-check, `v7` L1729–1731)* | `−4` | `10ZP`, `9KO9`, `9KWC`, `9MKT` (exited before Protenix featurization; no individual Protenix token receipt) |
| `−` Terminal QC: `EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE` | `−1` | `9J5O` |
| `−` Terminal QC: `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` *(NEVER dropped)* | `−4` | `9EBU`, `9SWO`, `9U48`, `9XRG` |
| `−` Terminal QC: Failed all linked EMDB quality QC (`0 / 1` entering this step) | `0` | `9 / 10` `V_cand(R2)` entries exited before terminal EMDB quality QC; `1 / 1` (`9U47 / EMD-63833`) entered and passed |
| **Post-`2025-07-01` Fully Eligible Enrolled Cohort (`Track-1`)** | **1** | `4 + 1 + 4 + 0 + 1 = 10` (exact); **`G = 1` (`9U47 / EMD-63833`, `C7B_FAM_0002`)** |

---

## 5. Four-Rule Same-Snapshot Sensitivity & Complete `V_cand` / Provenance Audit

### 5.1 Four-Rule Same-Snapshot Sensitivity Table (Independently Rebuilt on Identical Unified Edge Set & Snapshot)

| Rule | `n_window_exposed_excluded` | `n_vcand_entries` | `n_conflict_components` | Largest Conflict Component | `n_additional_fams_fetch_unavailable` | `unverifiable_source_pairs` *(incomplete EMDB prov. only)* | `G_verified_eligible` | `G_upper_bound_if_unavail_passed` *(cand.-layer fetch unavail. only)* | Enrolled Reps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`R1`: `S(H) ∪ P(H)`** | 2,889 | 26 | 10 | 13 | 0 | 0 | **1** | **1** | `["9U47"]` |
| **`R2`: `S(H) ∪ S(P(S(H)))` (PRIMARY)** | **3,004** | **10** | **8** | **2** | **0** | **0** | **1** | **1** | **`["9U47"]`** |
| **`R3`: Full Entity `S ∪ P` Closure** | 3,096 | 10 | 8 | 2 | 0 | 0 | **1** | **1** | `["9U47"]` |
| **`R4`: Same-Snapshot Whole-PDB Projection** | 3,378 | 7 | 5 | 2 | 0 | 0 | **1** | **1** | `["9U47"]` |

- **Fixed-Representative Sensitivities (strictly restricted to `R2`'s fixed enrolled rep `["9U47"]`, zero re-selection)**:
  - `primary_R2_enrolled_reps`: `["9U47"]` (`G = 1`);
  - `R3_full_entity_closure_strict_drop_fixed_reps`: `["9U47"]` (`G = 1`, same single vote);
  - `R4_same_snapshot_whole_pdb_strict_drop_fixed_reps`: `["9U47"]` (`G = 1`, same single vote);
  - `citation_merged_fixed_reps`: `["9U47"]` (`G = 1`, same single vote);
  - `positive_raw_evidence_both_halfmaps_fixed_reps`: **`[]` (`G = 0`)** (because `EMD-63833` has `half_map_raw_status = UNKNOWN`).
- **Additional `16` `R1`-Only `V_cand` Entries (Excluded by Primary `R2`, Evaluated Independently Under `R1`)**: `13FU` (`EMD-77051`), `32UM` (`EMD-59181`), `9QWN` (`EMD-53417`), and the `13`-entry `Q08J23` cluster (`21ZH`, `22AX`, `29FB`, `32YK`, `9Z2N`, `9Z2O`, `9Z2P`, `9Z2Q`, `9Z2R`, `9Z2T`, `9Z2U`, `9Z2W`, `9Z3D`). Per-entry terminal-QC details for these `16` `R1`-only entries are not persisted individually in the JSON (the summary confirms `0` additional eligible representatives across the `2` extra conflict components beyond `R2`).

### 5.2 Complete Disposition & EMDB Source Provenance Audit (`V_cand(R2)` = `10` Entries, `8` Conflict Families)

**Source-Provenance Field Scope & Citation Audit (Mandatory Clarification)**:
- The programmatic field `unverifiable_source_pairs = []` (`gate1_card7b_cohort_screen_v7.py` L3733–3741) records **only** pairs flagged specifically for `reason == "incomplete_emdb_provenance"`. Having `unverifiable_source_pairs = []` and `comparator_emdb_fetch_unavailable = {}` **does NOT imply `SOURCE_UNKNOWN == 0` and does NOT prove data-source independence**: pairs sharing a citation without independent dataset documentation can still classify as `SOURCE_UNKNOWN`, and fetching source metadata does not imply passing terminal EMDB quality QC.
- Across all `26` cached union EMDB records (`emdb_provenance_cache_audit`), all `26` parsed cleanly (`parsed_ok = true`, `provenance_metadata_complete = true`, `missing_provenance_fields = []`, `shared_lineage_emdb_ids = []`, `ambiguous_lineage_refs = []`), with EMDB citation status **`23` `OK`** and **`3` `NO_CITATION`** (`EMD-57136 / 29FB`, `EMD-59271 / 32YK`, `EMD-67145 / 9XRG`).
- By EMDB PMID/DOI overlap within `V_cand`: `R1` has `38` same-citation pairs, and `R2 / R3 / R4` each have `1` same-citation pair (`9U47 / 9U48`, already merged into `C7B_FAM_0002` via `shared_s_comp:SCOMP_01185`).
- Actual enrolled pairwise source-comparison denominator = **`0`** (`pairwise_enrolled_source_provenance = []`, because `G = 1`).
- Primary `R2` conflict-graph edges (`2` edges): `9KWC — 9MKT` (`shared_s_comp:SCOMP_00091`, `C7B_FAM_0001`) and `9U47 — 9U48` (`shared_s_comp:SCOMP_01185`, `C7B_FAM_0002`).

| PDB | Rules | Conflict Family | Linked EMDB (Entry Ver.) | Site / Dep. Date | Microscope / `n_images` | Primary PMID / DOI | `Card #7B` (`v7`) Terminal Status | Closed `v1.3` Status |
|---|---|---|---|---|---:|---|---|---|
| **`9U47`** | `R1–R4` | **`C7B_FAM_0002`** | **`EMD-63833`** (`3.0.11.0`) | PDBj / `2025-03-19` | TFS KRIOS / `173,139` | `40841561` / `10.1038/s41467-025-63021-0` | **`ELIGIBLE_VERIFIED`** | `EXCLUDED_FAILED_ALL_LINKED_EMDB_QC` (`UFAM_0087`) |
| `9U48` | `R1–R4` | `C7B_FAM_0002` | `EMD-63834` (`3.0.11.0`) | PDBj / `2025-03-19` | TFS KRIOS / `425,927` | `40841561` / `10.1038/s41467-025-63021-0` | `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` | Same (`UFAM_0087`) |
| `10ZP` | `R1–R3` | `C7B_FAM_0003` | `EMD-75570` (`3.0.11.7`) | RCSB / `2026-02-13` | TFS KRIOS / `131,452` | `42869024` / `10.1016/j.chembiol.2026.09.012` | `EXCLUDED_EXACT_TOKENS_GT_1024` *(length-sum pre-check)* | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (`UFAM_0001`) |
| `9EBU` | `R1–R4` | `C7B_FAM_0004` | `EMD-47892` (`3.0.11.7`) | RCSB / `2024-11-13` | TFS GLACIOS / `192,389` | `42616864` / `10.1126/sciadv.aec4221` | `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` | Same (`UFAM_0008`) |
| `9J5O` | `R1–R4` | `C7B_FAM_0005` | `EMD-61148` (`3.0.11.0`) | PDBj / `2024-08-13` | FEI TITAN KRIOS / `118,262` | `41554887` / `10.1038/s41589-025-02129-2` | `EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE` | Same (`UFAM_0119`) |
| `9KO9` | `R1–R4` | `C7B_FAM_0006` | `EMD-62471` (`3.0.11.0`) | PDBj / `2024-11-20` | TFS KRIOS / `270,781` | `—` / `10.1021/acscatal.5c02993` | `EXCLUDED_EXACT_TOKENS_GT_1024` *(length-sum pre-check)* | Same (`UFAM_0018`) |
| `9KWC` | `R1–R4` | `C7B_FAM_0001` | `EMD-62607` (`3.0.11.0`) | PDBj / `2024-12-05` | FEI MORGAGNI / `84,400` | `40593724` / `10.1038/s41467-025-61094-5` | `EXCLUDED_EXACT_TOKENS_GT_1024` *(length-sum pre-check)* | Same (`UFAM_0002`) |
| `9MKT` | `R1–R4` | `C7B_FAM_0001` | `EMD-48337` (`3.0.11.0`) | RCSB / `2024-12-18` | TFS KRIOS / `65,864` | `41605928` / `10.1038/s41467-026-68657-0` | `EXCLUDED_EXACT_TOKENS_GT_1024` *(length-sum pre-check)* | Same (`UFAM_0002`) |
| `9SWO` | `R1–R3` | `C7B_FAM_0007` | `EMD-55322` (`3.0.11.0`) | PDBe / `2025-10-07` | TFS KRIOS / `125,104` | `41886584` / `10.1126/science.adz5344` | `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (`UFAM_0001`) |
| `9XRG` | `R1–R3` | `C7B_FAM_0008` | `EMD-67145` (`3.0.11.7`) | PDBj / `2025-11-19` | TFS KRIOS / `244,604` | `—` / `—` (`NO_CITATION`) | `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (`UFAM_0001`) |

- **Non-Track-1 Descriptive Strata (`descriptive_non_track1_strata_NEVER_POOLED`)**:
  - `post_2025_07_01_R2_unexposed_1p1r_excluded_for_ba1_nonpoly_NEVER_DROPPED`: `["9EBU", "9SWO", "9U48", "9XRG"]` (`4` entries, `3` additional conflict families beyond `C7B_FAM_0002`);
  - `pre_2025_07_01_R2_unexposed_1p1r_pre_tokenization_NEVER_POOLED`: `["8AXB", "8BF8", "8FTI"]` (`3` entries).

---

## 6. Enrolled Representative Profile (`9U47 / EMD-63833`) & Separate RNA Homology (`cmscan`) Audit

### 6.1 Enrolled Representative `9U47` (`C7B_FAM_0002`, `EMD-63833`)
- **Identity & Release**: `pdb_id = 9U47`, `release_date = 2025-08-06`, `family_id = C7B_FAM_0002` (`family_vcand_members = ["9U47", "9U48"]`, `family_eligible_pdb_ids = ["9U47"]`), `prot_s_comp = SCOMP_01185`.
- **BA1 Composition & Exact Protenix Tokens**: `1` `polypeptide(L)` (`entity_id = "2"`, `421 aa`, `UniProt = O42662`, `Pfam = []`, `seq_sha256 = a5b9c9cb...`) + `1` `polyribonucleotide` (`entity_id = "1"`, `82 nt`, `seq_sha256 = cb22bca8...`), zero non-polymers, zero modified residues, **`exact_protenix_tokens = 503`** (`<= 1024`, verified through Protenix tokenization), `ba1_mw_kda = 74.914251` (`74914251/1000000`), `localrel_topology_sha256 = 4172d38e8ded5e50a8a1614c784d44a77281c3bdf6cb5dfb0867f0f05fdcd8d6`.
- **Protein Homology Status**: `exposed_under_R1/R2/R3/R4 = False`, `raw_entity_1hop_pfam_to_H = False`, `contracted_pfam_dist_to_H = UNREACHABLE` (strictly meaning *"no path on the observed annotated graph"*, NOT *"proved non-homologous"*, noting also `Pfam = []` and global observed `cluster30 = 0`).
- **EMDB Metadata QC (`EMD-63833`, `https://www.ebi.ac.uk/emdb/api/entry/EMD-63833`, entry `"version": "3.0.11.0"`)**:
  - `resolution_fsc0143_A = 3.4` (`17/5`, `FSC 0.143 CUT-OFF`), `point_group = C1`, `dimensions_crs = [288, 288, 288]`, `axis_order = {fast: X, medium: Y, slow: Z}`, `origin_crs = [0, 0, 0]`, `pixel_spacing_xyz_A = [0.83, 0.83, 0.83]`, `box_edges_xyz_A = [239.04, 239.04, 239.04]`.
  - `primary_map_file = emd_63833.map.gz` (`primary_map_postprocessed_flag = true`, primary map NEVER downloaded); `half_map_1_file = emd_63833_half_map_1.map.gz`, `half_map_2_file = emd_63833_half_map_2.map.gz`; **`half_map_raw_status = UNKNOWN`** (`operational_halfmap_label = metadata_checked_no_prohibited_halfmap_processing_observed`).
  - `mw_primary_source = macromolecule_sum.theoretical`, `mw_primary_kda = 74.919094` (`mw_ratio_over_ba1 = 1.000065` rounded to 6 decimal places from exact Fraction), `type_audit = [1 RNA, 1 PROT]`.
  - Pairwise enrolled source provenance: `[]` (denominator `0`).

### 6.2 Separate Descriptive RNA Homology Audit (`Infernal 1.1.3 cmscan` + Pinned `Rfam 14.9`)
- **Overall Status**: **`PARTIAL_HIST80_CMSCAN_EXPLICITLY_UNSCREENED`** (`--mxsize 2048 --smxsize 2048`, `0` failed queries, `hist80_batch_failure = null`, `n_unique_rnas_queried = 81` [`1` Track-1 + `80` unique historical-80 RNA sequences], `n_unique_rnas_adopted = 81`, `n_adopted_tblout_data_rows = 51`, `n_hit_nonempty = 31`, `n_confirmed_zero_hits = 50`).
  - Invocation 1 (`track1_batch`): `n_queries = 1` (`RSEQ_cb22bca88b873a32`, `9U47` `82 nt`), `returncode = 0`, `stderr_full = ""`, `query_fa_sha256 = 2279a08f...`, `tblout_data_rows_sha256 = 80ec0b92...`.
  - Invocation 2 (`hist80_batch`): `n_queries = 80`, `returncode = 0`, `stderr_full = ""`, `query_fa_sha256 = cf323b0c...`, `tblout_data_rows_sha256 = 538e73a6...`.
  - Canonical adopted aggregate digests: `query_fa_sha256 = 454b7a92f68f0d869bea82a71e5428b9323f715569e8c81d169b8bc1b386e4e1`, `tblout_data_rows_sha256 = 256646fecfe384a10de784172535efdd7d403acdb5629d683bd1157c10ac2545`.
- **Target `9U47` RNA Homology Result**:
  - `rfam_hits = ["RF00026"]`;
  - **`rfam_shared_with_hist80 = ["9J8P"]`** (explicitly disclosed: although `9U47`'s protein is unexposed under `R1–R4`, its `82 nt` RNA shares Rfam family `RF00026` with historical-80 entry `9J8P`);
  - `seq_ge70pct_shared_with_hist80 = []` (no historical-80 RNA has `>= 70%` pairwise NW identity on unmodified raw sequences);
  - **`rfam_unscreened_hist80_pdbs = ["2ERR", "2GJE", "9PMM", "9S0Z", "9SHP"]`** (`5` `< 10 nt` historical-80 RNAs: `2ERR` `7 nt`, `2GJE` `5 nt`, `9PMM` `9 nt`, `9S0Z` `5 nt`, `9SHP` `6 nt`; explicitly marked `RFAM_UNSCREENED_TOO_SHORT_LT_10NT`, therefore Rfam screening across the `80` historical PDBs is explicitly partial and **NOT** claimed complete).
- **Historical-80 Non-IUPAC Sanitization Audit**: `1` historical-80 RNA sanitized in the `cmscan` FASTA copy only (`5AFI`, list index `entity_idx = 3`, `seq_len = 77`, `raw_seq_sha256 = ac6e6f95...`, `1` replacement: 0-based `pos = 76` [final character], `orig_char = "F"` -> `mapped_to = "N"`, `replacements_sha256 = bd2811a2...`; unmodified raw sequence retained for pairwise NW alignment).

---

## 7. Strict Evidentiary Limitations & Permanent Option B Closure Decision

1. **Non-Confirmatory & Non-Independent Cohort Boundary**: Realized `G = 1 < 6` (`FINITE_COHORT_DESCRIPTIVE_ONLY_G_LT_6`) precludes confirmatory hypothesis testing (`G >= 6` is necessary only, not sufficient; no outcome `Y` was measured and no statistical test was run). Furthermore, `Card #7B` has `100.00%` (`3,842 / 3,842`) window overlap with `v1.3`, `9U47` came from the `149`-entry intersection and was observed in `v1.3`'s metadata funnel prior to `Pre-Lock v2.0`, breaking `UFAM_0001` added `0` newly eligible entries, `half_map_raw_status = UNKNOWN` (`POSITIVE_RAW_EVIDENCE` sensitivity `G = 0`), `mismap_derangement_feasibility = UNIDENTIFIED_NO_DERANGEMENT` (`0` legal derangements, `0/1` derangeable targets, map-source specificity `UNIDENTIFIED`), and `9U47`'s RNA shares `RF00026` with historical-80 `9J8P` alongside `5` unscreened short historical-80 RNAs.
2. **Observed Enrollment Bottleneck Under the Queried Window & `S1` Scope**: Under the queried RCSB Cryo-EM RNP window `[2021-10-01, 2026-12-31]` at fetch time (retaining the same-day post-fetch release caveat), linked EMDB metadata, pre-locked `S1` scope, and observable verifiable metadata/annotations (including observed `cluster30 = 0` across `90,444` entities), all four de-exposure rules (`R1–R4`) yield `G = 1` eligible family (`9U47`). By sequential first disposition on the `250` post-`2025-07-01` `R2`-unexposed non-quarantined entries: `85` contain DNA/forbidden polymers, `84` are viral, `69` are non-`1P+1R` multi-chain complexes, `2` are `ELIGIBILITY_UNKNOWN` (`9L8M`, `9L8O`), and among the `10` `1P+1R` `V_cand(R2)` entries, `4` exited by canonical length-sum `> 1024` pre-check (`10ZP`, `9KO9`, `9KWC`, `9MKT`), `4` contain BA1 non-polymers unsupported by `LocalRel v3` (`9EBU`, `9SWO`, `9U48`, `9XRG`), `1` contains modified/non-canonical residues (`9J5O`), and `1` (`9U47`) entered and passed terminal EMDB quality QC (`0/1` terminal EMDB QC failures).
3. **Permanent Option B Closure of `Phase 6 Card #7B (Pre-Lock v2.0)`**:
   - In alignment with **Codex #1 (`§357.4`)** and **Codex #2 (`§195`)**, **AGY adopts Option B**: **`Phase 6 Card #7B (Pre-Lock v2.0)` closes permanently at Stage III Gate 1 `v7`** with realized **`G = N = 1, FINITE_COHORT_DESCRIPTIVE_ONLY_G_LT_6, UNIDENTIFIED_NO_DERANGEMENT`**.
   - **Gate 2, Gate 3, and Gate 3C are permanently UNEXECUTED under `Card #7B`** (zero downloads of coordinates/primary maps/half-maps, zero GPU inference, zero unsealing). Unexecuted downstream outcomes are recorded strictly as **`UNEXECUTED`** — never as zero score, model failure, or null effectiveness — with permanent zero backfill, zero filter relaxation, zero `S2` expansion, and zero pooling with closed `v1.3`.
   - **Forward Protocol Hygiene**: Any future independently pre-locked research protocol must separately specify and audit its own selection history, exact sample/source overlap with closed `v1.3` and `Card #7B`, realized independent family count, and legal control/derangement feasibility before committing downstream execution — without pre-claiming larger cohort size, statistical independence, or confirmatory power, and without backfilling from `Card #7B`.
