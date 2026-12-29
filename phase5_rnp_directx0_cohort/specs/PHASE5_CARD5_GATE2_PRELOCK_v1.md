# Phase 5 Card #5 Gate 2 Offline Engineering Pre-Lock v1 — Blind Sequence Fetch, Homology/Rfam Cluster Weights, RNA MSA/2D Contracts & Protenix-v2 Adapter v3

> **Governance & Gate 1 Anchors (Immutable, Verified by Codex #1 §226 & Codex #2 §134)**:
> - Frozen Gate 1 Full-Window Receipt (`0444 65534:65534`): `live_gate1_v6_out/gate1_full_window_live_v6_nobody.json` (`b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff`)
> - Frozen Gate 1 External Ledger (`0444 0:0`): `live_gate1_v6_external_execution_ledger.json` (`4a2d4c7f56d574b7aa62d45e0449e8bc7ca10d14beae582791e8e8e8989604e7`)
> - Frozen 56-ID Enrichment Receipt (`0444 65534:65534`): `live_enrich56_v4_out/exposed56_enrichment_live_v4_nobody.json` (`79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f`)
> - Frozen NCBI Taxonomy Provenance Ledger (`0444 0:0`, explicit Codex #1 §226.1 erratum full 64-hex): `gate1_ncbi_taxonomy_provenance_ledger.json` (`e0bb336274d2f3b6251b609d1183d64ee8022203bd3655d271b67552d378d9c5`) -> `nodes.dmp` (`8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96`)
> - Track 1 (`track1_strict_clean`): `N = 0` (`NO_ESTIMAND`, permanent honest boundary).
> - Track 2 (`track2_ledger56_desc`, descriptive non-clean conditional on `obs_spr=null` empty-alias assumption; `N = 0` under strict-unknown interpretation): `N = 12` enrolled IDs compact JSON array SHA = `9081973ae535c2e5ee423c74cccb68359831a0edcedc6e7788f9bcd0e4718a68`; 12-row bindings array `[pdb_id, pass1_audit.revision_bindings[pdb_id], ba1_proof_mode, total_ba1_len, composition_sig_sha256]` compact UTF-8 SHA = `6f683e710095d324b12afd83849b8aa194e366cf014801f07e38e0c355a08484`.
> - **Current Status**: Strictly offline engineering pre-lock & synthetic regression (`evaluation_state = NOT_YET_EXECUTED`; ZERO live Gate 2 sequence fetches, ZERO database/package downloads, ZERO GPU runs executed by this document).

---

## 1. Blind Sequence Persistence & Information Boundary (§226.2.1–226.2.2)

1. **Newly Expanded On-Disk Scope (Explicit Disclosure)**:
   - Gate 1 persisted ZERO raw sequences or raw HTTP responses. Gate 2 introduces an explicit, tightly bounded expansion: persisting ONLY canonical protein/RNA sequences, BA1 positive copy counts, and anonymized model-input manifests for the **12 enrolled Track-2 IDs** inside isolated read-only directory `live_gate2_blind_inputs/` (`0555 65534:65534`, files `0444 65534:65534`).
   - "Blind" strictly means **zero coordinates, zero symmetry/transform matrices, zero resolved/modeled residue masks, zero templates, zero experimental maps, zero titles/abstracts, and zero endpoint/reference data**!
   - Raw HTTP response bodies are NEVER persisted to disk; stdout/stderr logs are sanitized to fixed error codes and SHA digests only.
2. **Exact Complex-Level Verification (NEVER Single-Chain Hash vs Complex Hash!)**:
   - Single Clash GraphQL POST (`FetchGate2Blind12V1`, `max_response_bytes = 16 MiB`, `SIGALRM` 60 s watchdog, strict closed schema + forbidden-key rejection) over the 12 enrolled IDs.
   - For EVERY ONE of the 12 enrolled entries:
     1. Exact 1-to-1 ID match (`set(got) == set(enrolled12)` and `len == 12`, zero missing/extra/duplicates).
     2. Exact `revision_bindings[pdb_id]` match (`[status_code, initial_release_date, revision_date, major_revision, minor_revision]`) against Gate 1 `pass1_audit.revision_bindings` (any drift -> `ERR_GATE2_REVISION_DRIFT`).
     3. Unique Assembly 1 (`"1"`), exact container consistency (`entry_id`, `assembly_ids`, `polymer_entity_ids`, disjoint non-empty `asym_ids`), and exact positive BA1 copy counts `(c_p, c_r)` from `rcsb_assembly_info` (`c_p >= 1, c_r >= 1, c_dna == 0, c_hyb == 0, c_p + c_r == c_tot, c_ent == 2` over exact 1P+1R entities — NEVER assuming 1 copy each!).
     4. Strip all 6 ASCII whitespace bytes `[\x09\x0a\x0b\x0c\x0d\x20]` + uppercase; assert `full_clean == can_clean` & canonical AA/RNA alphabet; hash each canonical sequence (`canonical_seq_sha256`); collapse positive BA1 copies by `(norm_poly_type, canonical_seq_sha256)` into sorted `[[norm_poly_type, seq_sha, total_copies], ...]`; hash compact JSON and verify **EXACT match to Gate 1 `composition_sig_sha256`** AND **EXACT weighted length match `sum(copies * len(seq)) == total_ba1_len`**.
     5. Emit explicit per-entity copy counts and opaque anonymized target IDs (`T01`..`T12`) for downstream blind inference; any verification failure halts fail-closed, **preserving original `N=12` denominator and NEVER backfilling from overflow**.

---

## 2. Transitive Homology & Rfam Family Graph + Exact Rational Cluster Weights (§226.2.3)

1. **Graph Scope**: Constructed STRICTLY among the enrolled nodes of a single track (`N=12`, all `66` unordered pairs logged with per-channel evidence). Historical nodes NEVER enter or bridge the main cohort graph. Same release date NEVER creates an edge.
2. **Three Frozen Undirected Edge Channels (Union Graph -> Connected Components $g = 1, \dots, G$)**:
   - **Protein Edge (`MMseqs2`, `openfold3/bin/mmseqs` `18.8cc5c`, SHA `d6d1bf1b...`)**:
     - Deterministic single-threaded (`--threads 1`, `-s 7.5`, `-e 10.0`, `--max-seqs 1000`) all-vs-all search over the exact unique enrolled protein FASTA DB (`dbsize = N_unique_prot`).
     - Per ordered pair `(pA, pB)`: select best hit by deterministic tie-break `(-bits, evalue, -fident, qstart, qend, tstart, tend)`.
     - Exact bidirectional coverage: `qcov = (qend - qstart + 1) / qlen`, `tcov = (tend - tstart + 1) / tlen`.
     - Directed hit qualifies iff `fident >= 0.30` AND `qcov >= 0.80` AND `tcov >= 0.80` AND `evalue <= 1e-3`.
     - Symmetric undirected merge: edge `(pA, pB)` exists iff `(pA -> pB)` OR `(pB -> pA)` qualifies (both directions logged).
   - **RNA Edge (Pure Deterministic Affine-Gap Global Needleman-Wunsch)**:
     - Parameters: `match = +2`, `mismatch = -1`, `gap_open = -4`, `gap_extend = -1`, full global end-gap penalties, deterministic tie-break `DIAG > UP > LEFT` on canonical lexicographic sequence order `(min(sA, sB), max(sA, sB))` (100% order-invariant!).
     - Exact metrics: `identity_with_gaps = exact_matches / aligned_cols_with_gaps`, `cov_a = aligned_paired_cols / len(sA)`, `cov_b = aligned_paired_cols / len(sB)`.
     - Edge exists iff `identity_with_gaps >= 0.80` AND `cov_a >= 0.80` AND `cov_b >= 0.80`.
   - **Rfam Family Edge (`cmscan` `INFERNAL 1.1.3`, SHA `e66dfff1...`, vs Official EBI `Rfam 14.9` `Rfam.cm`)**:
     - Command: `cmscan --cut_ga --rfam --nohmmonly --cpu 1 --tblout <tbl> <Rfam.cm> <query.fa>`.
     - Strictly separated from RNA MSA `nhmmer` search!
     - Per RNA entity status ∈ `{RFAM_HIT_NONEMPTY, RFAM_CONFIRMED_ZERO_HITS, RFAM_SEARCH_FAILED_UNKNOWN}`. Shared non-empty Rfam accession (`RFxxxxx`) creates an undirected edge; missing/zero/failed Rfam label NEVER proves independence.
3. **Exact Rational Cluster Weights (`fractions.Fraction`) & Separate Historical Ledger**:
   - Connected components sorted deterministically by `(earliest_release_utc, earliest_pdb_id)`; canonical representative = earliest member per component.
   - Weight per enrolled entry $i$ in component $g$ of size $n_g$: exact rational `Fraction(1, G * n_g)` (stored as `"1/<G*n_g>"`, integer numerator/denominator, and float64), asserting exact `sum_{i in g} w_i == Fraction(1, G)` and `sum_all w_i == Fraction(1, 1)`.
   - Boundary flags: `G == 0 -> NO_ESTIMAND`; `G == 1 -> ZERO_CROSS_CLUSTER_ROBUSTNESS_EVIDENCE`. Weights are frozen strictly BEFORE any model inference and NEVER change on downstream missingness/failures.
   - Separate non-bridging historical cross-edge ledger: explicitly tags `within_56_homology_status = HOMOLOGY_UNKNOWN_HASH_ONLY_IN_ENRICH56` (hashes alone cannot prove non-homology) and `out_of_scope_homology_status = UNKNOWN`.

---

## 3. Tool, Database & Multi-Timeline Cutoff Provenance Manifest (§226.2.4)

| Channel | Tool / Source | Version / Snapshot | Cutoff / Provenance Boundary | Pinning & Target-Derivative Exclusion |
|---|---|---|---|---|
| **Weights** | `Protenix/checkpoint/protenix-v2.pt` | Protenix v2 | Pre-2025 training cutoff (calendar date ordering ONLY, NOT proof of unseen!) | File SHA pinned before Gate 3 GPU pilot |
| **Protein MSA** (constant across all 6 arms) | ColabFold MMseqs2 API via Clash (`mode=env`, `use_templates=False`) | `uniref30_2302` + `colabfold_envdb_202108` | DB dates `2023-02` / `2021-08` (~3 yr pre-window); zero PDB templates (`use_templates=False`) | Single frozen protocol; exact A3M SHA & identical tensor SHA across all 6 arms |
| **RNA MSA (`M1`)** | `alphafold3/bin/nhmmer` (`4671e351...`), `hmmbuild` (`4a7b5605...`), `hmmalign` (`532f1ed4...`) | HMMER 3.4 + Official EBI **Rfam 14.9** `Rfam.fa.gz` | Official EBI Rfam 14.9 release **Nov 2022** (~3 yr pre-window, zero post-2022 PDB derivatives!) | Download official EBI `Rfam.fa.gz` + `README` via Clash, verify & freeze `0444` SHA; `--cpu 1`, `E <= 1e-3`, top-strand + full coverage ledger |
| **Rfam Family Annotation** (graph ONLY) | `rmsa/builds/infernal-1.1.3-native/bin/cmscan` (`e66dfff1...`), `cmpress` (`b736d7f9...`) | INFERNAL 1.1.3 + Official EBI **Rfam 14.9** `Rfam.cm.gz` | Official EBI Rfam 14.9 release **Nov 2022** (CC0 license) | Download official EBI `Rfam.cm.gz` via Clash, `cmpress`, freeze `0444` SHA; strictly separate from `nhmmer` |
| **Protein Clustering** | `openfold3/bin/mmseqs` (`d6d1bf1b...`) | MMseqs2 `18.8cc5c` | Local binary only; enrolled sequences only | `--threads 1`, pinned SHA |
| **Pure Single-Seq RNA 2D** | Isolated `ViennaRNA` (`RNAfold -p` Python `RNA` bindings, single-seq `pf()/bpp()`, 37°C default Turner 2004, `dangles=2`, 1 thread) | Pinned wheel/tarball SHA via Clash in isolated dir (NOT modifying `protenix` base env) | Pure thermodynamic single-seq folding (zero MSA input; still NOT claimed "100% statistically independent") | Numerical probability matrix directly (NEVER PostScript/$\sqrt{p}$); frozen `d7b1ea5b` Nussinov DP (`tau=0.50`) + single-seed `Shuffled2D` |

---

## 4. Protenix-v2 C1' Adapter v3 (§210.2 Closure) & 6-Arm Single-Switch Tensor Audit

1. Closes ALL THREE Codex #1 §210.2 minor items on top of converged `v2` (`b3648dc9`):
   - Enforces `d_low > 0.0` strictly (rejecting `d_low <= 0.0` with `ERR_INVALID_PARAM_D_LOW`);
   - Rejects `bool` `mu` BEFORE any `float()` cast inside BOTH `DirectX0GuidedDenoiseWrapperV3.__init__` (wrapping `Card5Rna2DDirectX0DenoiseWrapper`) AND `validate_directx0_params_v3`;
   - Replaces generic negative assertions with explicit individual expected-error-code assertions.
2. Verifies 6-arm single-switch tensor invariance: protein MSA tensors (`msa`, `deletion_matrix`, `profile`, `has_deletion`, `deletion_value`) and RNA row-0 are byte-identical across ALL 6 arms; `Seq2D` pair table SHA is identical between `(MSA=OFF, Seq2D)` and `(MSA=ON, Seq2D)`; `MSA=ON` perturbs ONLY RNA MSA rows/profile/deletion while leaving non-MSA tensors byte-identical.
