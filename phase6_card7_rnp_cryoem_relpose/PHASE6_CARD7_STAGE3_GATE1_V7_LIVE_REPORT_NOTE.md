# Phase 6 Card #7 — Stage III Gate 1 `v7` Live Report Disclosure Addendum Note (`Pre-Lock v1.3` Closure)

> **Immutable Joint-Reading Notice**:
> - This addendum note MUST be read jointly with the untouched frozen report [`PHASE6_CARD7_STAGE3_GATE1_V7_LIVE_REPORT.md`](file:///inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose/PHASE6_CARD7_STAGE3_GATE1_V7_LIVE_REPORT.md) (`11,407 B | 0o444 0:0 | sha256 = 770bf43e3e0456c497e95200a4c9e1906660774780111f69bd58f5641772c847`) and the five other untouched frozen `Pre-Lock v1.3` Gate 1 `v7` artifacts:
>   - `PHASE6_CARD7_PRELOCK_V1_3.md` (`20,885 B | 0o444 0:0 | 67a7abb98f9e5e4384f6f1b248afdbf8a0de2688ee3a202281994590d259b101`)
>   - `gate1_card7_cohort_screen_v7.py` (`115,492 B | 0o444 0:0 | 19f418790362736c5bead42b93bbe095f5c29d4a06706f56158f653147af89f9`)
>   - `live_gate1_v7_out/card7_stage3_gate1_cohort_screen_v7_nobody.json` (`10,853,158 B | 0o444 65534:65534`, dir `0o555 65534:65534 | 3c7b43df514e4174179dbed8fdcd82f4dca2d96460d75766c580cd55fdbf6d55`)
>   - `live_gate1_v7_external_ledger.json` (`90,027 B | 0o444 0:0 | 5e53983008ad91b129dcdbcbcf26ed8b0404225197c8cd8b2833689e59418c95`)
>   - `live_gate1_v7_run.log` (`391 B | 0o444 0:0 | f0238dfcccfc0794b10439c9df4d96d37ee9fa8e4add6beb99d78268afd0d373`)
> - This note resolves every disclosure and precision boundary identified in Codex #1 `§337.2–337.3` and Codex #2 `§186.1`. It does NOT modify any `Pre-Lock v1.3` rule, does NOT re-run or backfill Gate 1, and preserves the official permanent `Pre-Lock v1.3` closure outcome: **`N_entries_enrolled = 0, G_families_enrolled = 0, confirmatory_status = EMPTY_ESTIMAND, confirmatory_allowed = false, one_vote_per_family = true, zero_backfill_enforced = true`**, with Gate 2 / Gate 3 / Gate 3C permanently unexecuted (no paired observations, no effect estimate, no p-value, no inference of method failure or biological non-existence).

---

## 1. Verbatim Four-Part Provenance Disclosure & Snapshot Date Precision (Correcting Report L102–105)

The frozen report L102–105 referenced the four-part provenance disclosure in its section heading without listing the four clauses. They are transcribed verbatim from `card7_stage3_gate1_cohort_screen_v7_nobody.json` (`four_part_provenance_disclosure`, JSON L308–313):

1. **`1_release_window`**: `"Track-1 strictly release_date >= 2025-07-01 and <= 2026-12-31; full-frame homology bridges strictly reconciled inside [2021-10-01, 2026-12-31]"` — The main JSON records `snapshot_date_utc = "2026-12-31"`, whereas the external ledger records `summary.snapshot_date = null`; the two fields are NOT claimed to match value-for-value, and the fetch-time upper bound does not guarantee that no further entries are released later on `2026-12-31`.
2. **`2_protenix_v2_cutoff_provenance`**: `"Raw protenix-v2.pt (8f931f97) declared training cutoff 2025-06-30"`.
3. **`3_local_historical_80_exposure_ledger`**: `"Exact 80-ID union (exposed56=56 U card5_12=12 U card6_12=12) + bidirectional transitive obs_spr alias closure; 100% per-entity protein completeness verified; designated historical ledger scope ONLY"` — Scoped strictly to the designated 80-ID ledger (not exhaustive of external literature/benchmarks); complete per-entity graph evidence confirms protein entity accounting and does NOT imply that every external annotation field (e.g., cluster30/UniProt/Pfam) is non-empty.
4. **`4_contemporary_msa_db_cutoff`**: `"Contemporary ColabFold protein MSA DB cutoff is UNKNOWN -> Track-1 is strictly a conditional post-release cohort"`.

---

## 2. Exact Denominators, Pagination, Funnel Partition, and `UFAM_0001` Accounting (Clarifying Report L6, L20, L44–45, L105)

- **Pagination (Report L20)**: RCSB Search returned **`8` pages with page-size cap `500`**, yielding **`3,842` actual unique in-window Cryo-EM RNP entries** (the final page was partial; not `8 × 500 = 4,000`).
- **Exact In-Window Funnel Partition**:
  - `3,842 = 3,378` (`EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT`) `+ 260` (`EXCLUDED_PRE_2025_07_01_BRIDGE_ONLY`) `+ 4` (`QUARANTINED_UNANNOTATED_PROTEIN`) `+ 200` (post-`2025-07-01` unexposed annotated entries).
  - `200 = 70` (viral) `+ 59` (DNA/forbidden polymer) `+ 58` (non-`1P+1R` stoichiometry) `+ 6` (unsupported BA1 non-polymer in `LocalRel v3`) `+ 3` (exact tokens `> 1024`) `+ 2` (`ELIGIBILITY_UNKNOWN_BA1_INSTANCE_MISMATCH`) `+ 1` (modified/non-canonical residue) `+ 1` (`9U47`, `EXCLUDED_FAILED_ALL_LINKED_EMDB_QC`, counted once).
- **Union vs. In-Window Denominators (Report L6, L44–45)**:
  - Graph node union: `3,842` in-window `+ 80` historical `- 29` overlap `= 3,893` unique nodes (`26` bidirectional `obs_spr` alias edges; `80` transitive exposed IDs in graph).
  - `UFAM_0001`: **`3,340 / 3,893` (`85.8%`)** of **union graph nodes**, comprising **`3,309`** in-window entries `+ 31` out-of-window historical nodes. Its **`46`** historical exposed IDs include **`15`** in-window entries (not additive with `3,309`, NOT to be interpreted as "46 independent biological families", and graph connectivity does NOT prove pairwise direct homology between arbitrary member pairs).
  - The remaining **`21`** exposed-80 components account for **`69`** in-window entries (`3,309 + 69 = 3,378`, which is **`87.9%`** of the `3,842` in-window frame).
- **Edge Count & Causal Attribution Boundary (Report L44, L105)**:
  - `1,404,737` is the program's deduplicated edge count produced by star-linking annotation buckets (`gate1_card7_cohort_screen_v7.py` L1528–1554), NOT an all-pairs expansion across shared annotations.
  - Because `card7_stage3_gate1_cohort_screen_v7_nobody.json` does not store raw MMseqs2 TSV rows, all per-entity annotations, or per-reason edge tables, individual edges cannot be reconstructed from `v7` artifacts alone, and `v7` alone cannot prove how many exclusions are attributable specifically to whole-PDB co-occurrence bridging versus true homology. Accordingly, Report L105 wording `"eliminating UFAM_0001 whole-PDB multi-protein hub percolation"` is bounded to: **"aiming to reduce bridging introduced by co-occurrence of distinct proteins within the same PDB entry (actual effect to be verified)"**.
- **Exact Gate 0A -> Gate 1 Mapping (Substantiating Report L45 `7/11`)**:
  - From frozen `gate0a_census_v1_out/card7_gate0a_strict_summary_v2.json` (`sha256 = 790dd0882490e9c45097ade352b0854202ed995ca857a132d120d58a53c0b76e`), stratum `POST_2025_07_01_ONE_P_ONE_R_UNEXPOSED80_le1024_RNA_ge15` (`11` coarse clusters, `54` total entries), exact 100%-member disposition in Gate 1 `v7`:

| Gate 0A Rank | Representative | Members (`n`) | Gate 1 `v7` Component(s) | Gate 1 `v7` Primary Disposition(s) |
|---:|---|---:|---|---|
| #01 | `9OY6` | 24 | `UFAM_0001` (24/24) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (24) |
| #02 | `32YK` | 14 | `UFAM_0001` (14/14) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (14) |
| #03 | `9KU4` | 4 | `UFAM_0001` (4/4) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (4) |
| #04 | `9EBU` | 4 | `UFAM_0008` (4/4) | `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` (4) |
| #05 | `9U48` | 2 | `UFAM_0087` (2/2) | `9U48`: `EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3` (1); `9U47`: `EXCLUDED_FAILED_ALL_LINKED_EMDB_QC` (1) |
| #06 | `43YH` | 1 | `UFAM_0001` (1/1) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (1) |
| #07 | `9J5O` | 1 | `UFAM_0119` (1/1) | `EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE` (1) |
| #08 | `9QWN` | 1 | `UFAM_0001` (1/1) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (1) |
| #09 | `9XRG` | 1 | `UFAM_0001` (1/1) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (1) |
| #10 | `9XZR` | 1 | `UFAM_0062` (1/1) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (1) |
| #11 | `9YMD` | 1 | `UFAM_0001` (1/1) | `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (1) |

  - Summary: `7` of `11` coarse Gate 0A clusters (`#1, #2, #3, #6, #8, #9, #11`; `46/54` entries, 100% of each cluster's members) mapped into `UFAM_0001`; `#10 (9XZR, 1/1)` mapped into exposed component `UFAM_0062`; `#4`, `#5`, and `#7` were unexposed under `v7` and received non-exposure primary dispositions.

---

## 3. Quarantine Precedence, Primary-Disposition-Only Boundaries, `MMseqs2`, `polypeptide(D)`, and Empty RNA Homology (Clarifying Report L43, L90–94)

- **Quarantine Precedence (Report L90)**: All `6` PDBs flagged in `quarantined_unannotated_protein_pdbs` (`23WQ, 8I3Q, 8WRV, 9K31, 8VZ6, 9V7X`) are present in the 3,842-entry window; `8VZ6` and `9V7X` are also historical-80 IDs and received primary disposition `EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT` (exposure takes precedence), leaving `4` entries whose primary disposition is `QUARANTINED_UNANNOTATED_PROTEIN`.
- **Primary Disposition Only — Downstream Gates Unevaluated (Report L91–94)**:
  - The **`58`** non-`1P+1R` entries (`21` old-graph components, with `UFAM_0002` and `UFAM_0008` also appearing among the `6` BA1 non-polymer entries) exited at `gate1_v7` L1150 on stoichiometry BEFORE canonicality, non-polymer, exact Protenix token count, `LocalRel v3` topology, and EMDB QC checks. Their `21` old-graph components do NOT establish 21 independent families or 21 downstream-eligible families.
  - The **`6`** BA1 non-polymer entries exited at L1182 as their first blocking criterion; removing that criterion does NOT imply that all downstream checks (exact tokens, topology, EMDB QC) would pass.
  - The **`2`** descriptive pre-`2025-07-01` entries (`8FTI [UFAM_0068]`, `8WRT [UFAM_0011]`) carry `pre_emdb_status = "PASS_PRE_TOKENIZATION_AND_EMDB"` and were NOT run through Protenix tokenization or EMDB QC; they are pre-filter descriptive counts only, never pooled with Track-1.
- **`polypeptide(D)` & `MMseqs2` Audit Precision (Report L26–43)**:
  - Across all `13` background `polypeptide(D)` entries (`8B7Y, 8Y5K..P, 8YDE..J`), `cluster30`, `UniProt`, and `Pfam` annotations on the `D` entities were all empty in live RCSB metadata (all 13 entries entered exposed components via their `L` proteins). `8YDH/8YDI/8YDJ` were identified by `v7` itself (not derivable from the truncated `v5` log).
  - `max_hits_per_query = 10,216 < max_seqs_cap = 10,316` verifies only that the `--max-seqs` cap was not hit; it does NOT prove zero missed homology edges. Raw TSV row count `104,362,384` is `4,272` below `10,216^2` without implying every other directed pair is present or exactly `4,272` pairs are missing. Among the `87` partial-`X` background UIDs (`303` entities; `0` historical-80 or alias owners), `16` had local diagonal self-hit span `< 50%` of sequence length (shortest `3/122`); local self-hit audit verifies alignment presence/non-crash, not bilateral coverage.
- **Empty RNA Homology Annotation**: `separate_rna_homology_annotation` in `v7` JSON is `{"by_pdb_id": {}, "cmscan_audit": {"status": "SKIPPED_MOCK_OR_EMPTY"}}`. RNA homology was NOT evaluated or excluded in `v7`.

---

## 4. EMDB QC Audit Scope & Online Coverage Anomaly Precision (Clarifying Report L98–100 & Pre-Lock v1.3 L49)

- **Actual EMDB Audit Scope**: Consistent with `gate1_v7` L2260–2294, EMDB QC was invoked **only for entries passing all preceding filters** — specifically **`1` entry / `1` linked EMDB (`9U47 / EMD-63833`)**. Full-window per-link EMDB auditing across all `3,842` entries was NOT performed.
- **Strict Inference Boundary from `v7` Alone**: `EMDB_QC_SPACING_X_MISSING_UNIT_OBJ` on `9U47 / EMD-63833` proves solely that on `1/1` live response reaching EMDB QC, `map.spacing.x` did not return a `dict` (under `v7` L1833, seven distinct inputs — missing `spacing`, missing `x`, null/numeric/string/list `x`, or `pixel_spacing`-only — yield this identical error code). From `v7` alone, actual EMDB JSON layout, biological eligibility, half-map independence, downstream `dimensions`/`crossreferences`/`sample`/`MW` checks, and global EMDB REST incompatibility remain undetermined. Even as a strict frozen-frame upper bound, altering this single check alone could add at most `1` vote (`< 6`), which cannot confer confirmatory status and is never used for backfill.
- **Separation from Subsequent Schema Probe**: Any post-closure read-only metadata schema check of `EMD-63833` (such as Codex #1 `§337.4`) is strictly external to `Pre-Lock v1.3`, does NOT re-screen `v1.3`, and confers zero eligibility to `9U47` under `Pre-Lock v1.3`.
