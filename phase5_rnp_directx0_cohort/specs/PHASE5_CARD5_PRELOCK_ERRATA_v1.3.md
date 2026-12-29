# Phase 5 Card #5 Pre-Lock Errata v1.3 — Dual-Track Exposure-Bounded Cohort Architecture & 56-ID Enrichment Field Scope

> **Precedence**: `Errata v1.3` > `Errata v1.2` (`5b3583dd7c1052ab950271069a59230eeceafd4e1ef01c2254cb83b5756c5b7e`) > `Errata v1.1` (`6ff6a40ae087ed050548d4651f9158c4c116ef4e33598672c0f3cba127bb6e5b`) > `Pre-Lock v1.0` (`06b6712a80f2bf1d0b1dc6691ca61cde3d38987743a1b0d09481dc2fc2168fca`) > superseded draft `v0.1` (`23b05795`, retained untouched).
> **Strict Pre-Window Lock Integrity**: Frozen **STRICTLY BEFORE ANY FULL-WINDOW QUERY** over `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)` (`n_enrolled_real = 0`; zero new window candidates inspected; only the single known-exposed `9ZIF` 2-POST minimal schema probe `0d21f5f1` has run).
> **Authority Separation**: **Codex #2** audits **ONLY** written statistical estimands, cohort/track definitions, and disclosure rules (never grants engineering, network, data-access, installation, or execution permission). **Codex #1** audits offline engineering, code/mock verification, and boundary integrity.

---

## 1. Cross-Cited Audit Receipts

- **Codex #2 §124** (`CONVERGED` on written statistical & disclosure spec `5b3583dd > 6ff6a40a > 06b6712a`).
- **Codex #1 Offline Convergences & Live `9ZIF` Single-Sample Receipt Audit**:
  - Gate 0 (`§196` `CONVERGED`: `492b0bc4`, `67ebafce`, native FP32 schedule `05f6e75a`);
  - Offline Exposure Projection (`§200.2`: `4aad98ff → 097b3dce`, 15/16 approved public sources, 56 unique exposed PDB IDs; `EXECUTION_REPORT_DAY1_AND_G_STAGE1_2.md` `PENDING` vs `f87402d6`);
  - `9ZIF` Single-ID Probe (`§204`, `§214` `CONVERGED`: `65aa000b → 048ff834`; `§216` `440fd69d → 59d39820` verifying live single-shot receipt `0d21f5f1` + external execution ledger `6fd0cadb`, `rc=0`, `1.310709 s`, strictly bounded to `9ZIF` observation only);
  - Gate 1 Full-Window `v3` Synthetic Pack (`§206` `CONVERGED`: `a988ed20 → 5a233d6e`, `a4c810fd`, `3458c608 → 82f53cc6`);
  - Gate 2 Zero-Data CPU Adapter `v2` (`§210` `CONVERGED`: `b3648dc9 → 03eecc74`, `da3b5fb9 → 54bb621f`; `v1` `df061d5f` retained untouched as discrepancy record).

---

## 2. Three-Layer Exposure Gap Accounting & Dual-Track Cohort Architecture (Responding to Codex #1 §216.2)

### 2.1 Original Ledger Preservation & Post-Projection Supplement Provenance
- Frozen offline projection `097b3dce` (56 verified public exposed PDB IDs from 15/16 approved public Markdown sources) remains **permanently untouched**.
- Any public RCSB metadata enrichment of those exact 56 already-exposed IDs is frozen as a **separate dated supplement** co-citing `097b3dce`, exact UTC execution time, and exact query/script SHAs — NEVER back-dated as having existed prior to the first API request!

### 2.2 Explicit Gap Applicability Matrix (Frozen Before Any Window Query)
Every known historical exposure gap is explicitly documented across both exposure pathways (`direct_id_or_alias` and `exact_whole_complex_ba1_composition`):

| Gap ID | Source / Nature | Status | Direct ID/Alias Applicability | Exact BA1 Composition Applicability |
|---|---|---|---|---|
| `GAP_DAY1_SHA_MISMATCH` | `EXECUTION_REPORT_DAY1_AND_G_STAGE1_2.md` (disk SHA ≠ `f87402d6`) | `PENDING_UNPARSED` | `POSSIBLY_APPLICABLE_UNBOUNDED` | `POSSIBLY_APPLICABLE_UNBOUNDED` |
| `GAP_UNPROJECTED_PHASE1_3` | Unlisted Phase 1–3 inventories & unapproved extra trials | `PENDING_UNLISTED` | `POSSIBLY_APPLICABLE_UNBOUNDED` | `POSSIBLY_APPLICABLE_UNBOUNDED` |
| `GAP_MANUAL_VIEWS_OFFLINE` | Unrecorded manual candidate inspections & unverified offline aliases | `PERMANENT_UNKNOWN` | `POSSIBLY_APPLICABLE_UNBOUNDED` | `POSSIBLY_APPLICABLE_UNBOUNDED` |
| `GAP_LEDGER56_UNPROVEN_BA1` | Any entry among the 56 verified exposed IDs whose BA1 per-entity copies remain unproven after public RCSB GraphQL lookup | `PER_ENTRY_EVALUATED` | `EVALUATED_VIA_ID_AND_OBS_SPR` | `RULED_OUT_ONLY_BY_PROVEN_NECESSARY_INCOMPATIBILITY_ELSE_UNKNOWN` |

- **Necessary-Condition Incompatibility Rule for `UNPROVEN_BA1` Entries Among the 56**: For a historical entry `H` in the 56-ID ledger whose exact BA1 per-entity copy multiset is `UNPROVEN_BA1`, exact whole-complex BA1 composition collision with a candidate `C` (which has a proven Protein+RNA-only BA1 composition) may be ruled out **ONLY** when mathematically proven impossible by non-guessed metadata of `H`:
  1. `H` has proven positive DNA or nucleic-acid hybrid instances in BA1 (`C_dna > 0` or `C_hyb > 0`), OR `H`'s BA1 has `C_p < 1` or `C_r < 1` or `(C_p + C_r) < C_tot`; OR
  2. `H`'s proven BA1 `polymer_monomer_count`, `polymer_entity_instance_count`, `polymer_entity_instance_count_protein`, or `polymer_entity_instance_count_RNA` is non-null and strictly unequal to `C`'s proven BA1 value; OR
  3. At least one `(polymer_type, full_seq_sha256)` present with positive copy count in `C`'s proven BA1 does **NOT** appear anywhere in `H`'s entry `polymer_entities` set (since every positive-copy entity in `H`'s BA1 must come from `H`'s entry polymer entities!).
  - If NONE of (1)–(3) holds (or required fields of `H` are null/missing), composition collision with `H` is **NOT** ruled out and MUST be marked `UNKNOWN` (NEVER guessed!).

### 2.3 Dual-Track Pre-Locked Cohort Architecture (Never Replacing Track 1!)
Because unbounded gaps (`GAP_DAY1_SHA_MISMATCH`, `GAP_UNPROJECTED_PHASE1_3`, `GAP_MANUAL_VIEWS_OFFLINE`) cannot be proven disjoint from `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)` without violating scope boundaries, this Errata pre-locks **TWO explicitly separated cohort tracks** BEFORE any full-window query:

1. **Track 1 — Original Strict Clean Cohort (`N_clean_strict`, 100% UNCHANGED from `v1.2`)**:
   - Applies the exact `v1.2` (`5b3583dd`) rule verbatim: ANY unresolved possibly-applicable exposure gap isolates the candidate as `ISOLATED_EXPOSURE_UNKNOWN`.
   - Under the open unbounded gaps tabulated in §2.2, Track 1 is **honestly pre-declared expected to yield `N_clean_strict = 0` (`NO_ESTIMAND`)**.
   - Track 1 is **NEVER replaced, dropped, or hidden** — it is ALWAYS reported first in every Gate 1 funnel ledger and Gate 3 report!
2. **Track 2 — Pre-Locked Audited-56-ID-Ledger-Bounded Descriptive Cohort (`N_ledger56_desc`, `N_cap = 12`)**:
   - **Explicit Framing**: Strictly a **finite-cohort mechanistic descriptive cohort bounded to the audited 56-ID public ledger (`097b3dce` + its dated RCSB public enrichment supplement)** — NEVER labeled "globally unseen", NEVER labeled "strict clean", NEVER promoted to replace Track 1, and NEVER modified post-hoc after observing window counts!
   - **Deterministic Funnel & Four-Tier Exposure Precedence (Within Audited-56-ID Scope)**:
     Every candidate retains ALL raw flags (`flag_direct_id_or_alias`, `flag_exact_composition_derived`, `flag_exposure_coverage_unknown_within_56`, `flag_out_of_scope_unbounded_gaps_present = True`) and receives strictly ONE primary exposure reason within Track 2:
     1. `EXPOSED_DIRECT_ID_OR_ALIAS` — hits bidirectional transitive case-normalized alias closure across window `obs_spr` + all 56 audited IDs & their public RCSB `obs_spr` aliases (excluded; single subtraction even if other flags fire);
     2. `EXPOSED_EXACT_COMPOSITION_DERIVED` — proven whole-complex BA1 unordered multiset matches any `PROVEN_BA1` entry in the enriched 56-ID ledger (excluded);
     3. `ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER56` — candidate's **own** BA1 composition cannot be proven (`UNPROVEN_BA1`), OR candidate cannot be ruled out by §2.2 necessary-condition incompatibility from an `UNPROVEN_BA1`/missing-metadata entry among the 56 audited IDs (isolated — never enrolled!);
     4. `NOT_DETECTED_IN_AUDITED_56ID_LEDGER` (co-citing exact enriched-56 SHA & `097b3dce`) — NONE of (1)–(3) fired, candidate's own identity & BA1 composition are proven, and all 56 audited entries are provably ruled out on both direct/alias and whole-complex BA1 composition pathways!
   - **Downstream Qualification, Dedup & Cap (Identical to `v1.0/v1.2`)**:
     - Track 2 candidates passing Tier 4 still undergo ALL eligibility checks (BA1 Protein+RNA only, BA1 length `<= 1024`, canonical sequences, proven non-viral taxonomy, container/assembly equality, alias-ambiguity isolation), cross-candidate exact-composition deduplication BEFORE capping, and chronological `(initial_release_utc, canonical_pdb_id)` prefix cap **`N_cap = 12`** (reporting pre-cap qualified count, enrolled count, overflow count, boundary day, same-day overflow, and sensitivity counts).
   - **Identical Locked Statistical Estimands on Track 2**:
     - Gate 2 homology/family clustering (`MMseqs2` + frozen global RNA NW + Rfam) freezes connected components $G$ and cluster-equal weights $w_i = 1/(G n_g)$ strictly BEFORE any model inference, with tri-state `historical_family_overlap ∈ {TRUE, FALSE, UNKNOWN}` (co-reporting `UNKNOWN` for out-of-scope gaps).
     - All `v1.2` outcome & reporting rules apply identically to Track 2: 6-state disjoint per-set status (`UNEXECUTED_OR_EVAL_FAILED`, `PARTIAL_CANDIDATES_MISSING`, `NO_SOLUTION_ALL_5_INFEASIBLE`, `UNRANKABLE_NO_FINITE_RANKING_SCORE`, `DELIVERED_FAIL_SCORE`, `DELIVERED_PASS`), Kleene 3-valued dual-set conjunction (`PR_DockQ_equal2 >= 0.23`), 9-cell missingness table (`D`, `A`, `A/D`, full-cohort missingness admissible range), leave-one-cluster-out with `SPANS_ZERO`, target-equal `1/N`, joint descriptive `2×3` primary family, `S-B / C-B / S-C` three-way decomposition, and Fold-vs-Interface firewall.
   - **Zero-Enrollment Integrity**: If Track 2 ALSO yields `N_ledger56_desc = 0`, report `N_ledger56_desc = 0` (`NO_ESTIMAND`) honestly — zero window expansion, zero rule relaxation, zero backfilling!

---

## 3. Explicit New Public Metadata Field Scope for 56-ID Enrichment

- Enriching the 56 already-exposed public PDB IDs (`097b3dce`) via public RCSB Data GraphQL (`3` read-only batches `25+25+6`, Clash-only, zero new candidates, zero alias chasing) explicitly adds two public metadata field groups NOT included in the single-ID `9ZIF` probe (`a547e235`):
  1. `pdbx_database_PDB_obs_spr { id pdb_id replace_pdb_id }` — strictly used as undirected alias edges (NEVER fetched or chased as new entries);
  2. `entity_poly { pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can }` — strictly processed **in-memory** to compute `sha256(full_seq)` and `len(full_seq)` for whole-complex BA1 composition signatures and necessary-condition incompatibility descriptors; **ZERO raw sequence strings are written to any output file or log**.
- This is explicitly recorded as a **new public-metadata scope** (NOT an extension of the single-ID `9ZIF` schema probe authorization) and requires standalone offline mock engineering review BEFORE any live 3-batch execution.
