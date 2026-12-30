# Phase 5 Card #6 Pre-Lock Specification (`v1.0`)
# Multi-Family Long-RNA RNP Cohort (`L_RNA >= 25 nt`, `total_ba1_len <= 2000`) × `RNA MSA` × Blind `LocalRel v3` Physical Safety Valve (`2 × 2` Factorial)

- **Document Status**: Frozen Pre-Lock `v1.0` (`evaluation_state = NOT_YET_EXECUTED`, zero Card #6 sequence fetches, zero Card #6 MSA searches, zero Card #6 GPU runs, zero Card #6 reference access).
- **Governing Standing Directives**:
  1. Strict 3-agent bilateral audit (`AGY` lead × `Codex #1` offline engineering/math/code/execution audit × `Codex #2` written statistical/disclosure audit).
  2. **Explicit Mega-Complex Exclusion Cap (User Directive)**: **`total_ba1_len <= 2000`** (strictly skipping all `> 2000`-residue/token mega-complexes such as ribosomes and spliceosomes; zero chain dropping or truncation allowed).
  3. **Unmodified Base Model**: `Raw protenix-v2.pt` (`8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`), deterministic FP32 `C10/S5/200`, `TF32=False`, Math SDPA, `LAYERNORM_TYPE=torch`.
  4. **Zero-Leakage Firewall**: Zero access to coordinates, resolved masks, reference mmCIFs, Cryo-EM maps, or forbidden paths (`refs_asm1`, `eval_sealed*`, `late`, `EXECUTION_REPORT_DAY1_AND_G_STAGE1_2.md`) throughout Gate 0–3B. All outbound network requests strictly via Clash proxy (`http://127.0.0.1:7890`, `NO_PROXY=localhost,127.0.0.1,::1`).

---

## 1. Prior-Contact Stratification & Cohort Enrollment Contract (`C6-0`)

### 1.1 Window & Mandatory Prior-Contact Disclosure
- **Release Window**: `[2025-12-01T00:00:00Z, 2026-12-01T00:00:00Z)` (same post-cutoff calendar window queried in Card #5 Gate 1 receipt `b6ff1061`).
- **Explicit Frame-Contact Disclosure**: Because Card #5 Gate 1 (`b6ff1061`) already exposed entry-level metadata (IDs, release dates, eligibility dispositions) for `1,184` entries in this window, Card #6 **does NOT claim** that the sampling frame was previously unseen at the metadata level. Prospective status applies strictly to **un-scored Card #6 targets** whose sequences/MSAs/predictions/references have never been evaluated. Furthermore, Card #6 pass rates **MUST NEVER** be subtracted from Card #5 pass rates as an intervention effect (cohort and protocol differ).
- **Mandatory Non-Overlapping Prior-Contact Ledger (per entry, plus raw flags & timestamps)**:
  1. `SCORE_OR_REF_VISIBLE_AND_LOCALREL_DEV`: The `12` evaluated Card #5 targets (`9PMM, 9PQV, 9PQW, 9PSA, 9PSB, 9PSC, 9PTG, 9PTJ, 9XZQ, 9XZS, 9S0Z, 9SHP`) — **hard-excluded** from Card #6 enrollment (and permanently recorded as the disjoint `LocalRel v3` development set if authorized for dev check).
  2. `HISTORICAL_56ID_LEDGER_EXPOSED`: The `56` historical IDs from `exposed56_enrichment_live_v4_nobody.json` (`79dc8e77`) — matched via direct ID, alias/superseding component, AND exact BA1 composition signature (with copy vector).
  3. `METADATA_ONLY_VISIBLE_CARD5_GATE1`: Remaining window entries whose metadata appeared in `b6ff1061` (zero sequences, zero coordinates, zero scores accessed).
  4. `PRIOR_CONTACT_UNKNOWN_OUT_OF_SCOPE`: Any unbounded pre-ledger historical contact (explicitly preserved in Track 1).
- **Dual-Track & `obs_spr = null` Disclosure**:
  - **Track 1 (`track1_strict_clean`)**: Isolates any entry with `PRIOR_CONTACT_UNKNOWN` or prior metadata contact (`METADATA_ONLY_VISIBLE_CARD5_GATE1`) if strict zero-contact is required — explicitly expected to be `N = 0` (`NO_ESTIMAND`) within this window.
  - **Track 2 (`track2_ledger68_desc`, Conditional Descriptive Non-Clean Track)**: Excludes the audited `56 ∪ 12 = 68` IDs (direct ID + alias + exact copy-aware composition signature), and permanently co-discloses **BOTH** (a) conditional frozen-receipt interpretation assuming `obs_spr = null` means empty alias list, AND (b) strict-unknown interpretation without that assumption (`N = 0`, `NO_ESTIMAND`).

### 1.2 Provable Multi-Subunit BA1 Copy-Count Contract (Zero Unproven GraphQL Assumptions)
- **Supported Polymer Composition**: Only `polypeptide(L)` and `polyribonucleotide` entities in BA1 (`0` DNA, `0` hybrid, `0` non-canonical/ambiguous sequence letters outside standard 20 AA / `ACGU`, `0` viral taxonomy verified via official pinned NCBI `nodes.dmp` `8730c688`).
- **Entity & Chain Caps (Anti-Mega-Complex & Exact-Permutation Guarantee)**:
  - Polymer entity counts in BA1 (strictly positive-copy entities): `1 <= n_prot_entities_pos <= 4`, `1 <= n_rna_entities_pos <= 2`.
  - Total BA1 polymer chain count: `2 <= sum(c_e) <= 8`.
  - Exact copy-class permutation budget: `prod(c_e!) <= 120` (guarantees 100% exhaustive optimal bijective chain matching in DockQ & fold evaluation with ZERO silent 500-cap truncation!).
- **Hard Size & Length Gates (Applied ONLY After BA1 Copy Vector Is Uniquely Proven)**:
  - **Total BA1 Polymer Length Ceiling (Hard User Rule)**: `total_ba1_len = sum_{e: c_e > 0} c_e * L_e <= 2000` (inclusive of `2000`), AND verified post-featurization exact unclipped model token count `n_tokens == total_ba1_len <= 2000` (strictly standard 1-residue = 1-token polymer check; zero chain splitting or deletion!).
  - **Long-RNA Entry Gate**: `max_{e in RNA, c_e > 0} L_e >= 25` nt (inclusive of `25`). Explicitly documented as a **length proxy ("at least one RNA chain of length ≥ 25 nt in BA1")**, NOT a proof of folded structure; any shorter companion RNA chain in BA1 is retained intact.
- **Strict BA1 Copy-Vector Proof Rules (No Coordinates, No Operation Matrices)**:
  - A candidate's BA1 copy vector `c = (c_1, ..., c_K)` over all entry polymer entities is `PROVEN` ONLY via one of two mathematically airtight paths:
    1. **Path P1 (Explicit Authoritative Instance-to-Entity BA1 Enumeration)**: Available ONLY if verified on live schema without reading coordinates/matrices: unique `assembly_id == "1"`, complete entry polymer entity set, every BA1 polymer instance carries a unique instance key (distinguishing symmetry copies of the same source chain!) mapped to an exact `entity_id`, and exact sum checks pass against total polymer instance count, protein instance count, and RNA instance count. *(Never conflates `asym_id` list, deduplicated chain names, or `1 copy per entity` with actual BA1 copies!)*
    2. **Path P2 (Exact Exhaustive Non-Negative Integer Solver)**: Using proven exact entry polymer entity types/lengths and proven BA1 aggregate counts (`total_poly_inst`, `prot_inst`, `rna_inst`, and optionally `polymer_monomer_count` ONLY when proven equal to `sum c_e L_e` under full canonical length semantics), enumerate ALL non-negative integer vectors `c_e >= 0` (setting `c_e >= 1` ONLY for entities explicitly proven present in BA1!).
       - `0` solutions -> `CONTRADICTION_FAIL_CLOSED`;
       - `>= 2` solutions -> `ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES` (**NEVER** prune competing solutions using `<= 2000`, `>= 25`, or quota to fabricate uniqueness!);
       - Exactly `1` unique solution -> `PROVEN_UNIQUE_INTEGER_SOLUTION` (discarding `c_e == 0` entities from BA1 composition ONLY after uniqueness is proven across all `c_e >= 0`!).
  - Cross-candidate exact copy-aware composition deduplication retains the earliest `(release_day_utc, pdb_id)` representative.

### 1.3 Full-Frame Homology/Rfam Cluster Graph & Deterministic Round-Robin Quota (`k = 2`, `N_cap = 12`)
- **Full-Frame Partition First (Preventing Induced-Subgraph Splitting of `A—B—C` Bridges)**:
  - Fetch blind canonical polymer sequences ONLY for the deduplicated eligible candidate pool (zero coordinates, zero resolved masks).
  - Build the transitive undirected union cluster graph over **ALL eligible candidates simultaneously** (identical thresholds to Card #5: protein `MMseqs2` `>= 30%` identity & `>= 50%` bidirectional coverage, OR global RNA Needleman-Wunsch `>= 70%` identity & `>= 70%` length ratio, OR shared `Rfam 14.9` `cmscan` family hit `E <= 1e-5` on any RNA entity).
  - Connected components of this **full eligible frame graph** define the permanent cluster labels `C01, C02, ..., C_G_frame`.
- **Deterministic Round-Robin Quota Enrollment (`N_cap = 12`, per-cluster cap `k = 2`)**:
  - Within each full-frame cluster, order eligible members by `(release_day_utc, pdb_id)`.
  - Order clusters by their earliest member's `(release_day_utc, pdb_id)`.
  - **Round 1**: Enroll the 1st member of each cluster in cluster order until `N = 12` or all clusters visited.
  - **Round 2**: If `N < 12`, enroll the 2nd member of each cluster (with `>= 2` members) in cluster order until `N = 12` or all clusters exhausted.
  - **Permanent Label & Weight Lock**: Enrolled targets **permanently keep their original full-frame cluster labels** (never rebuild induced subgraphs after quota truncation!). Primary cluster-equal weights are `w_i = 1 / (G_enrolled * n_g_enrolled)` over the enrolled original-cluster partition (with `n_g_enrolled <= 2` guaranteeing `G_enrolled >= ceil(N / 2)` and `max_cluster_share <= 2 / N` when `N > 0`; target-equal weights `1 / N` always co-reported).
  - **Active-Cluster Disclosure & Zero Post-Hoc Rescue**: `G_active` (number of enrolled clusters containing at least one target with verified non-empty effective `M1` RNA MSA perturbation on a `>= 25 nt` RNA entity) is computed strictly blind in Gate 2 and reported separately from `G_enrolled` and Rfam family count. If `G_active < 4`, Card #6 downgrades strictly to descriptive-only — **ZERO post-hoc DB swaps, zero backfill, zero window expansion, zero repartitioning**.

---

## 2. `2 × 2` Factorial Intervention Design (`C6-1`)

### 2.1 Row Factor — Single-Switch RNA MSA (`M0 = OFF` vs `M1 = ON`)
- **Pinned Baseline Database (Option A — Comparable Single-DB Baseline)**:
  - Official local pre-existing `rfam_14_9_af3_c90.fa` (`809,140` sequences, SHA `d7451e28...`, searched deterministically via `nhmmer` HMMER 3.4 `--noali --cpu 1 -E 1e-3 --incE 1e-3` per unique RNA entity sequence `(entity_id, seq_sha256)`).
  - **Permanent Provenance Disclosure**: Local FASTA source release, license, content cutoff upper bound, and target-derived sequence exclusion remain marked **`UNKNOWN`** (local mtime and absence of PDB IDs in headers do NOT prove pre-cutoff content isolation). Exact raw query bytes, hit-to-row traceability, and separation of `RAW_ZERO_HITS` / `NHMMER_HITS_NONEMPTY` / `SEARCH_FAILED` are logged per RNA entity.
  - **Multi-Entity Tensor Wiring**: Protein MSAs (all unique protein entities retrieved via fixed single-protocol ColabFold contemporary-DB background, explicitly disclosed as non-cutoff-isolated) and RNA MSAs (all unique RNA entities) are bound strictly by `(entity_id, canonical_seq_sha256)` and mapped to all BA1 copies (`asym_id`), tokens, and atoms with full reverse verification. Across `M0` and `M1`, all protein MSA tensors (`msa`, `has_deletion`, `deletion_value` across all 10 recycling cycles), all non-MSA tensors, and all 200-step diffusion RNG trajectories (`u` and `v`, `S=5` each) are proven bit-identical.

### 2.2 Column Factor — Blind Physical Safety Valve `LocalRel v3` (`RAW = x_raw` vs `LREL = LocalRel v3`)
- **Strict Blindness & Single-Pass Independence Contract**:
  - Gate 3B runs `4` diffusion groups per target (`M0 u`, `M0 v`, `M1 u`, `M1 v`; `20` raw slots total), immediately freezing all `20` raw coordinates `x_raw`, raw full-precision confidence scores, and RNG receipts FIRST.
  - `LocalRel v3` runs **independently per single slot** receiving **ONLY** `(x_raw_single_slot, anonymous_ccd_topology)`. It NEVER accesses confidence rankings, other slots, target IDs, cluster labels, or experimental references.
  - Runs **deterministically ONCE per slot** (`CPU FP64`, `torch.use_deterministic_algorithms(True)`, single thread, fixed canonical atom/edge ordering) — **ZERO multi-start cherry-picking, ZERO fallback to `RAW` on failure, ZERO tuning on Card #6 targets**.
- **Independent Frozen Non-Target-Specific Ideal CCD Parameter Table (`LOCALREL_IDEAL_CCD_V1`)**:
  - Frozen explicit ideal bond lengths & bond angles from standard Engh & Huber (20 canonical AAs, peptide `C-N = 1.329 Å`, C-term `C-O / C-OXT = 1.250 Å`) and Parkinson/Gelbin (4 canonical RNAs `A/C/G/U`, phosphodiester `O3'-P = 1.607 Å`, 5'-terminal `P-O5' = 1.600 Å`, `P-OP1/OP2/OP3 = 1.485 Å`), covering 100% of canonical `ccd_bonds_array` edges (explicitly verifying 100% edge coverage; zero guessing on missing/unsupported edges!).
- **Stage 1 — Deterministic `SE(3)`-Equivariant 3-Point Terminal Covalent Re-Seeding**:
  - Triggered strictly for terminal atoms with canonical CCD bond `> 2.2 Å`:
    - **Protein C-terminus (`O` or `OXT`)**: Handles BOTH cases (`O` broken while `OXT` anchored in `[1.0, 1.6] Å`, AND `OXT` broken while `O` anchored in `[1.0, 1.6] Å`). Uses the **3 non-collinear anchor atoms `(CA, C, O_valid)`** to construct an exact right-handed planar frame and places the broken oxygen symmetrically across the `CA-C` bisector at `d = 1.250 Å`, `angle(CA-C-O_new) = 118.0°` (`100% SE(3)`-equivariant). If BOTH `O` and `OXT` are broken, or `(CA, C, O_valid)` is degenerate/collinear (`sin(theta) < 0.1`), **fails closed explicitly (`LOCALREL_DEGENERATE_TERMINAL_ANCHOR`)**.
    - **RNA 5'-terminus (`P, OP1, OP2, OP3`)**: Uses the **3 non-collinear anchor atoms `(C4', C5', O5')`** (never a 2-point degenerate axis!) to construct a right-handed orthonormal basis `(e1, e2, e3)`, placing `P` at canonical trans-staggered `d(O5'-P) = 1.600 Å`, `angle(C5'-O5'-P) = 120.5°`, dihedral `(C4'-C5'-O5'-P) = 180.0°`, and `(OP1, OP2, OP3)` at fixed canonical tetrahedral positions (`d = 1.485 Å`, `angle(O5'-P-OPk) = 109.47°`, azimuths `0°, 120°, 240°` around `O5'-P`, `100% SE(3)`-equivariant). If `(C4', C5', O5')` is broken (`> 2.2 Å`) or collinear (`sin(theta) < 0.1`), **fails closed explicitly**.
  - Never deletes atoms and never fabricates absent atoms.
- **Stage 2 — Deterministic All-CCD-Bond + Full-Complex Steric Relaxation (`CPU FP64`)**:
  - Optimizes strictly with fixed step budget (`max_steps = 300`, deterministic L-BFGS / Adam with fixed seed-free FP64 gradient) over:
    1. All canonical CCD covalent bonds (`ccd_bonds_array` with frozen ideal lengths `LOCALREL_IDEAL_CCD_V1`, including any stretched `O3'-P` or `C-N` bonds!);
    2. Local 1-3 angle/bond distances (for non-broken local pairs) + chiral volume preservation + planar ring preservation;
    3. **ALL non-bonded steric clashes `< 2.15 Å` (same-type PP/RR, exempting covalent SG-SG) and `< 2.35 Å` (cross-type PR)** refreshed deterministically via sorted pair lists;
    4. Anchor tether (`w_far = 5.0` outside `8.0 Å` of any broken/clashing atom; `w_near = 0.02` inside) — explicitly logging **separate** Stage-1 re-seeding displacement, Stage-2 relaxation displacement, total displacement (`RMS` and `max`), and **interface Cα/C1' distance-matrix drift** (`max_abs_drift_A`, `rms_drift_A`). Never claims "micro-perturbation" when large terminal re-seeding or long backbone breaks occur!
- **Identical External Independent Geometry Verifier & Selection Rule**:
  - BOTH `RAW` and `LREL` are checked by the **exact same external independent FP64 verifier** over identical atom & bond sets: `breaks_all_ccd_gt22 == 0` AND `clashes_all_nonbonded_lt15 == 0` (checking **PR + PP + RR**, NOT PR-only!) AND `chiral_flips == 0` AND `ring_piercings == 0` AND `all_finite == True`.
  - BOTH `RAW` and `LREL` rank feasible slots using the **exact same frozen `RAW` full-precision confidence score** (smallest slot index `0..4` tie-break), explicitly reporting execution failures separately from complete 5-slot `NO_SOLUTION_ALL_5_INFEASIBLE` (both counted in locked denominator).
  - **Development-Only Verification Boundary**: Before freezing `LocalRel v3` for Card #6, offline engineering validation uses synthetic adversarial cases (rigid `SE(3)` equivariance, chain/atom permutation invariance, 2× cold-start bit-identity, `O` vs `OXT` both directions, degenerate/collinear fail-closed, PP/RR/PR clashes, ring-piercing, long `O3'-P` break) PLUS optional development diagnostic ONLY on already-closed Card #5 blind coordinates (strictly disjoint from Card #6; zero Card #5 reference re-evaluation unless explicitly authorized separately).

---

## 3. Pre-Locked Statistical Endpoints, Multiplicity & Regression Monitoring (`C6-2`)

### 3.1 Strict Endpoint Hierarchy (Adopting Codex #2 §144)
- **SOLE Primary Descriptive Contrast**:
  - **`M1_LREL vs M0_LREL`** on delivery-inclusive dual-set binary pass **`Y_prim`** (`u` AND `v` both have a geometry-feasible Top-1 with `PR-DockQ >= 0.23` across the complete native PR interface set; full unrounded IEEE-754 FP64 threshold; missing/incomplete interface = `UNKNOWN`).
  - Finite-cohort **cluster-equal** net change $A_{\text{CE}} = \sum w_i (Y_i^{(1)} - Y_i^{(0)})$ (original full-frame cluster labels) co-reported alongside **target-equal** $A_{\text{TE}}$, observable weight $D$, exact missing-data admissible range (explicitly labeled *not a confidence interval*), full 9-cell transitions, and dual-weight leave-one-cluster-out (`CE` and `TE` separated).
- **Key Secondary Descriptive Contrasts (Cannot Override Primary Conclusion)**:
  - `M0_LREL vs M0_RAW` (delivery rescue under `M0`),
  - `M1_LREL vs M1_RAW` (delivery rescue under `M1`),
  - `M1_RAW vs M0_RAW` (raw baseline RNA MSA contrast),
  - **`2 × 2` Interaction** `(M1_LREL - M1_RAW) - (M0_LREL - M0_RAW)` computed **strictly on the common 4-arm valid set (`D_all4`)** with identical weights/scale, reported as a standalone difference-of-differences row (NEVER sharing 9-cell transition columns).
- **Strict Separation of Delivery, Selection & Slot-Matched Effects**:
  - Report separately: (a) `Y_prim` (delivery-inclusive), (b) per-set delivery status (`DELIVERED_PASS`, `DELIVERED_FAIL`, `NO_SOLUTION_ALL_5_INFEASIBLE`, `UNEXECUTED_OR_EVAL_FAILED`), (c) unconstrained `Y_raw` (`raw_unconstrained_top1`), (d) fixed-slot paired continuous deltas (`S=5 × 2` slots/target, `LREL - RAW` on the exact same slot), (e) same-raw-Top1 before/after deltas, and (f) sample-switching transition matrix between `RAW` and `LREL` blind-selected Top-1.
- **Exact Exhaustive Multi-Subunit Evaluation**:
  - Native PR interface discovery over all clean polymer chains; exact exhaustive copy-class permutation search (`prod(c_e!) <= 120`, zero silent truncation, never allowing PP interfaces to alter PR chain mapping); equal-weighted mean over complete native PR interface set (any missing interface -> `UNKNOWN`); per-chain fold metrics & explicitly defined intra-/inter-chain `3D BP F1` denominator (`n_defined / n_total`).

### 3.2 Mandatory Regression Monitoring ("退步监测" — NOT a Non-Inferiority Proof!)
- For BOTH `M0_LREL vs M0_RAW` and `M1_LREL vs M1_RAW`:
  - Report the 4 mutually exclusive delivery transitions: `lost_deliverable`, `newly_deliverable`, `both_deliverable`, `at_least_one_unknown`.
  - Report individual target-level and cluster-level `ΔPR-DockQ`, `ΔFnat`, `ΔRNA TM`, `ΔRNA C1' RMSD`, **worst-case single-slot and single-target drops**, direction conflicts (each metric pair reported individually AND simultaneous intersection reported separately), missingness, and dual-weight leave-one-cluster-out.
  - **Pre-Locked Regression Monitoring Alarm Triggers** (explicitly labeled *regression monitoring alarms*; zero alarms **does NOT prove non-inferiority or zero true distortion**):
    - Alarm R1: Any target exhibits `Y_raw: 1 -> 0` transition (`LREL` vs `RAW`);
    - Alarm R2: Any target exhibits `Y_prim: 1 -> 0` (`lost_deliverable`);
    - Alarm R3: Any target's 10-slot mean `ΔPR-DockQ(LREL - RAW) < -0.020` (full-precision FP64, common valid slots);
    - Alarm R4: Cohort slot-matched mean `ΔPR-DockQ(LREL - RAW) < -0.010` (evaluated under BOTH cluster-equal and target-equal weights).
  - Triggering any alarm forces prominent red-flag disclosure in the final report without post-hoc re-tuning.
