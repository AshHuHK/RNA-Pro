# Phase 5 Card #5 Formal Pre-Lock v1.0 — Independent Prospective RNP Cohort (`C5-0C`), RNA MSA × RNA 2D Direct-`x_0` Mechanistic Study (`C5-1`), and Separate Experimental-Map Leaderboard (`C5-2`)

> **Governance Status**: Frozen written specification **`v1.0`** (`0444 0:0`), superseding draft `v0.1` (`23b05795`, retained untouched) strictly for Phase 5 Card #5.
> **Explicit Authority Separation (Codex #2 §118 & Codex #1 §192)**:
> - **Codex #2 (Statistical & Disclosure Audit)** certifies **ONLY** written evidentiary scope, statistical estimands, bias/multiplicity boundaries, and reporting contracts. Codex #2 review **NEVER** grants network, data-access, installation, engineering, reference, map, weight, or GPU execution permission.
> - **Codex #1 (Engineering & Execution Audit)** independently audits code, synthetic/mock verification, isolation, and explicit stage-by-stage execution sign-offs.
> - **Current Execution Status**: **ZERO** external network queries, **ZERO** package installations, **ZERO** `C5-0C` real API calls, **ZERO** database/corpus ingestion, **ZERO** reference/map access, and **ZERO** GPU/weight runs are authorized by this document alone. Each real execution stage requires separate explicit Codex #1 sign-off after bilateral convergence on this `v1.0` contract and all offline zero-data/mock-API tests.

---

## 1. Historical Receipts, Carryover Cross-Citations & Evidentiary Scope

All prior frozen artifacts remain unmodified. Required cross-citations:
1. **Card #4 Stage-1B Permanent Dual `ELIGIBILITY_STOP`**: `PHASE5_CARD4_STAGE1B_CLOSURE_NOTE_v1.md` (`4a92044f64e4297ae5145e05e74766081354cef27e033c236a74a69ff3a46942`), sealing Case-1 (`b8347e33 / 0022ce62`) and Case-2 (`6e1c0ec2 / bc5ad2a0`, Codex #1 §190 `30f06f39 -> 124e6ea0`). Both stops produced **zero inference and zero model effect estimate**; they are neither two zero-effect results nor prior independent validation for Card #5.
2. **Card #5 Draft v0.1 & Bilateral §192 / §118 Audit Chain**:
   - Draft `v0.1`: `PHASE5_CARD5_COHORT_AND_RNA_2D_PRELOCK_DRAFT_v0.1.md` (`23b057956b2cc481984ddb5476c2a92c4f9fc7a5cc941d9defa6a6d030bc62b7`, superseded & untouched).
   - Zero-data self-test `v1`: `test_phase5_card5_rna2d_directx0_synth_v1.py` (`81a87d993c8c8a90909e6413c153b72140b1d5836277e740d27b02b63b44c85f`) -> `card5_rna2d_directx0_synth_audit_v1_nobody.json` (`964d7b6b5217d0d6d16a59f132d3fae0f372ffda92afbdbcbc54f05440532467`), replayed by Codex #1 §192 (`p5_c5_replay192_s{1,2}.json`, `4.042104 / 3.269318 s`).
   - Codex #1 §192 counterexample suite: `RFM_discuss/work_codex1/p5_c5_extra192.py` (`e10bb19f66a5e0aeeb5df2ed4e610ae935eb6ff64d5eac5640c8968a296e81d5`) -> `p5_c5_extra192.{a,b}.txt` (`f3e51b9471b78d72438852cd5323cbb8f6c234665e4ceb61f2518b35f7a5be97`).
   - Codex #1 §192 engineering pre-lock spec: `RFM_discuss/work_codex1/p5_c5_prelock192.md` (`9a3ccd05dc9610740de105fd16cb37907c9d28e0e2329f79e7bfd2f7563a3e9d`).
   - Codex #2 §118 statistical & disclosure review: `RFM_discuss/work_codex2/phase5_statistical_review118.md` (`9a402649a18719f3669c694777933b5663796d75fb201f4f61b123310ef80b7a`).
3. **Accurate Historical Baseline Attribution (Corrected from Draft v0.1)**:
   - `9ZIF` (`+0.209223`, early dev `u`-set `ON_U vs OFF_U`) and `9GBZ` (`+0.1463`, `cmsearch` full pipeline vs `OFF`) are individual deltas, **not** dual-set pass rates.
   - Phase 5 Card #1 main 6-target `nhmmer` 4-family macro delta `+0.028542` (`8Z1F` = `63.26%` of total delta) is **raw** (`unrelaxed`), whereas dual-set pass `0/6 vs 0/6` is **`LocalRel`-relaxed** (`8b147273 / ce139263`).
   - Card #4 Stage-1A trajectory parity was verified **strictly on CPU dummy models** (real `protenix-v2.pt` H800 on-device parity remains to be verified under a separate future gate).
   - Card #5 currently has **`n_enrolled_real = 0`**; this document specifies a prospective enrollment and analysis plan only.

---

## 2. Module `C5-0C`: Shared Independent Prospective RNP Cohort Protocol

`C5-0C` strictly separates four execution boundaries: **(1) Public Metadata Enrollment** -> **(2) Offline Input/Search Construction** -> **(3) Blind Inference & Lock** -> **(4) Single Locked Reference Evaluation**.

### 2.1 Fixed Sampling Frame, Snapshot Integrity & Funnel Denominators
- **Fixed Half-Open UTC Recruitment Window**: Single complete enumerated snapshot over `[T_start_utc, T_end_utc)` (NOT rolling enrollment), with `T_start_utc` lower bound on initial public release date, pre-locked deterministic ordering key `(initial_release_date_utc, canonical_pdb_id)`, and pre-locked sample cap / stopping rule (if same-day ties exceed cap or window yields fewer than cap, record exact tie-handling/shortfall per rule; **never** change the window or backfill after inspecting any model output!).
- **Immutable Query & Proxy Contract**: Freeze canonical query JSON, variable bindings, response schema, page size, stable sort key, retry/failure policy, client/dependency SHAs; ALL outbound internet requests strictly via Clash proxy (`http://127.0.0.1:7890`; proxy unavailable -> immediate fail-closed, zero direct fallback).
- **Snapshot Consistency**: Never switch snapshot mid-pagination. Record raw total hit count, per-page entry counts & byte SHAs, first/last page boundary IDs and revision checks, deduplication deltas, and exact exclusion reasons. If snapshot consistency cannot be verified, mark the snapshot `INCOMPLETE_SNAPSHOT` and halt!
- **Full Funnel Ledger (Retained at Every Step)**: Separately count: (a) raw returned records, (b) distinct canonical IDs, (c) duplicates/obsolete aliases, (d) pre-screening ineligible by exact reason, (e) eligibility-`UNKNOWN` (isolated & excluded from clean cohort without silently disappearing from funnel), (f) formally enrolled cohort `N_enrolled`, (g) post-enrollment input-missing / parse-failed / search-unavailable, (h) single-arm unavailable, and (i) endpoint evaluation-missing. **Once enrolled (`N_enrolled`), NO entry may ever be dropped from its original denominator or weight due to downstream MSA failure, 2D failure, runtime timeout, `NO_SOLUTION`, or missing evaluation!** True zero hits (e.g., `0` RNA MSA hits after completed search) are strictly separated from unobtained/failed search (`SEARCH_FAILED / UNKNOWN`).

### 2.2 Strict Layered Field Whitelist & Zero-Reference Leakage
- **Discovery Layer**: Returns ONLY canonical entry ID, initial release date, and active/obsolete status.
- **Detail Layer (Strictly Whitelisted)**: Canonical entry ID & obsolete/superseded aliases, initial release & latest revision dates/versions, experimental method, Bio-Assembly #1 (`BA1`) assembly ID, polymer entity IDs, polymer entity types, full & canonical sequences + SHA-256, **exact `BA1` copy count per entity** (NEVER approximated by asymmetric-unit chain count!), and source NCBI TaxID list + taxonomy lineage version.
- **Strict Inclusion Criteria**:
  - `BA1` polymer composition contains **ONLY protein and RNA polymer entities**, with **at least one protein entity AND at least one RNA entity** (`zero DNA`, `zero protein-DNA/RNA-DNA hybrids`).
  - Total full polymer length summed across ALL `BA1` entity instances `<= 1024` residues/nucleotides.
  - Non-polymer bystanders (ions/ligands/solvents), synthetic/chimeric constructs, mixed/unknown taxonomy, and non-canonical or ambiguous residue letters are handled explicitly by deterministic rules; any entry whose non-viral status or unique `BA1` copy/sequence integrity cannot be positively established is isolated as `ELIGIBILITY_UNKNOWN` / `EXCLUDED_TAXONOMY_OR_SEQ`.
- **Forbidden Fields (Schema-Rejected Fail-Closed)**: Query and parser MUST reject any payload containing coordinates, symmetry/transform matrices, resolved/modeled residue masks, reference mutations/structures, contacts/interfaces, titles/abstracts, cryo-EM density maps, or target-specific templates. Downstream blind inference receives **ONLY** opaque anonymized target IDs, polymer types, `BA1` copy counts, canonical sequences, and audited blind input features.

### 2.3 Scope-Bounded Exposure Ledger & Multi-Timeline Channel Matrix
- **Approved Public Exposure Ledger (NEVER Global-Workspace Claim)**: Frozen BEFORE the first API request using ONLY approved public ID inventories and custodian-exported minimal exclusion flags covering Phases 1–5, prior group/kill-test logs, public reports/addenda, approved raw ID ledgers, approved cache names/input indices, trial/failed runs, historical dev aliases, published map mappings, and discussion-named targets. **Strictly forbidden**: ad-hoc recursive workspace scanning or reading another channel's logs, sealed/staged refs, `late`, coordinates, maps, or unapproved caches to compile the exclusion ledger!
  - Where historical coverage has gaps or unverified aliases, record **`UNKNOWN`** and bound claims strictly to **"not detected in audited exposure ledger (`<ledger_sha>`)"** — NEVER an absolute "never seen anywhere" label!
  - Separately record: (i) exact canonical/obsolete ID overlap, (ii) same-source/derived-entity overlap, (iii) family/homology cross-overlap with historical sets, and (iv) chronological visibility & accessor log initialized at enrollment.
- **Multi-Timeline Cutoff Matrix**: A later calendar release date establishes **calendar date ordering ONLY**, NOT proof of being unseen by model training. Separately tabulate for each channel — (1) `Raw protenix-v2.pt` weights, (2) distillation/templates, (3) protein MSA search DBs, (4) RNA MSA search DB (`Rfam`), (5) family annotations, (6) external RNA corpora, and (7) RNA 2D predictor — its exact version, provable cutoff range, initial release vs revision dates, direct/derived overlap, and `UNKNOWN` entries (`UNKNOWN` is NEVER promoted to "unseen"!). Explicitly distinguish temporal extrapolation from contemporary-DB retrieval.
- **External RNA Corpus Contamination Gate (e.g., Stanford RNA 3D Folding)**: Remains `BLOCKED` until a standalone provenance & contamination audit proves zero 3D coordinates, zero labels/scores, zero PDB templates, zero post-cutoff/target-derived entries, and pinned source SHA-256. Any ambiguity -> fail-closed (do not ingest; retain any affected target in its original denominator!).

### 2.4 Exact Deduplication, Transitive Homology Graph & Primary Cluster-Equal Estimand
- **Exact Duplicate Check**: Flag exact duplicates by (a) canonical PDB ID, (b) obsolete/superseded alias, and (c) unordered multiset of `(polymer_type, canonical_seq_sha256, ba1_copy_count)`.
- **Transitive Homology & Family Graph (Frozen Rules, Applied Before Any Inference)**:
  - **Protein Edge**: Single pinned `MMseqs2` pairwise alignment (pinned mode, sensitivity, DB size, tie-breaking, candidate truncation): sequence identity `>= 30%`, bidirectional alignment coverage `>= 80%`, `E <= 1e-3`.
  - **RNA Edge**: Single frozen deterministic Needleman-Wunsch global alignment (pinned match/mismatch, gap open/extend, end-gap policy, deterministic tie-break traceback): exact matches / aligned-columns-with-gaps `>= 80%`, bidirectional aligned coverage `>= 80%`.
  - **Rfam Family Edge**: Shared Rfam family annotation creates an additional edge; **missing Rfam label NEVER proves family independence** (recorded as `FAMILY_UNKNOWN`).
  - **Conservative Transitive Component Rule**: If ANY same-polymer-type chain pair across two enrolled complexes satisfies the protein edge, RNA edge, OR Rfam edge, connect the two complexes with an undirected edge. Partition the enrolled cohort into **$G$ connected components** $g = 1, \dots, G$ of sizes $n_g$ ($\sum_{g=1}^G n_g = N_{\text{enrolled}}$). Separately flag cross-component bridging via short chains, historical cross-edges (marking historical entries lacking verifiable sequences as `HOMOLOGY_UNKNOWN`), and the earliest-release canonical representative per component as an auxiliary index. **Note**: Connected components are a conservative grouping convention for correlation accounting — they do **NOT** prove statistical independence between components!
- **Locked Primary Estimand (NO Post-Hoc Weight Switching!)**:
  - **Primary Estimand**: **Finite-cohort cluster-equal-weighted net change** retaining **ALL** enrolled entries with fixed enrollment weights $w_i = \frac{1}{G \cdot n_g}$ (weights are permanently fixed at enrollment and NEVER change by arm availability).
  - **Mandatory Co-Reporting**: Always publish alongside the primary cluster-equal-weighted estimate: (a) $G$, max cluster share $\max_g (n_g / N_{\text{enrolled}})$, and per-component contributions; (b) leave-one-component-out direction sensitivity; (c) **raw transition counts (`00 / 01 / 10 / 11 / missing`)**; and (d) **target-equal-weighted (`1 / N_enrolled`)** rate. *(Illustration from Codex #2 §118: 3 clusters `(+1,+1,+1,+1), (-1), (-1)` give target-equal `+1/3` vs cluster-equal `-1/3` — both must be disclosed and weight selection after seeing results is strictly forbidden!)*
  - Boundary rules: `G == 0` -> no estimand; `G == 1` -> zero cross-cluster robustness evidence.

---

## 3. Module `C5-1`: `2 × 3` RNA MSA × RNA 2D Direct-`x_0` Mechanistic Design

### 3.1 Fixed Inputs, Single Pipelines & `2 × 3` Arm Structure
- **Fixed Protein Input**: Single pre-locked protein MSA protocol constant across all 6 arms (identical frozen tensors per target).
- **Single Pre-Locked RNA MSA Pipeline (`MSA ∈ {OFF, ON}`)**:
  - **Mainline choice**: Single-sequence **`nhmmer`** (following Phase 5 Card #1 mainline; NEVER switching to `cmsearch` or `nt_rna` or external competition archives based on hits/performance!). Historical `HMMER 3.4` / `809,140`-seq `rfam.fasta.gz` is treated strictly as a provenance lead until exact Rfam release number, timestamp, license, compressed/uncompressed SHA-256, index, sequence count, and target-derivative exclusion are verified before real search sign-off.
  - Lock exact binary SHA, wrapper, thread count (`1`), DB size, E-value/strand thresholds, column projection, deduplication, hit ordering, truncation, cropping, padding, and gap encoding. Duplicate copies of the same RNA entity within one entry NEVER count as additional hits.
  - **Separate Coverage Accounting & Pre-Locked Low-Coverage Stratum**: Report separately (i) raw hits, (ii) deduplicated non-query valid rows (removing query, exact duplicates, and same-entry copy repeats), (iii) rows entering `Protenix-v2`, (iv) `Neff`, (v) confirmed zero hits (`0`), and (vi) `SEARCH_FAILED / UNKNOWN`. Low-coverage stratum (`dedup_nonquery_valid_rows < 10`, with multi-entity aggregation locked as `min` across RNA entities unless single-RNA) is frozen strictly from input metadata BEFORE inference and treated as **exploratory descriptive stratification ONLY**!
  - `cmsearch` may only be proposed later as a separate pre-locked pipeline experiment when shared family priors are explicitly studied.
- **Single Pre-Locked Pure Single-Sequence RNA 2D Predictor (`2D ∈ {OFF, Seq2D, Shuffled2D}`)**:
  - **Preferred choice (NOT yet installed; requires separate offline installation & SHA audit)**: Pinned offline `ViennaRNA` partition-function numerical base-pair probability matrix (`RNAfold -p`, reading numerical probability matrix directly — NEVER parsing PostScript/dot-plot symbol sizes or $\sqrt{p}$!). Pin exact binary/dependency/thermodynamic-parameter SHAs, temperature, salt, dangle option, single-sequence-only constraint, threads (`1`), symmetry, zero diagonal, row sums `<= 1`, 1-based -> 0-based conversion, and quantization precision before tie-breaking.
  - **Non-Independence Disclosure**: Single-sequence `Seq2D` has **no direct MSA input pathway** and is shared identically across `MSA=OFF` and `MSA=ON` rows; however, it is **NEVER claimed "100% statistically independent"** (shared sequence difficulty, evolutionary signal, and model training history can still induce statistical dependence).
  - **Canonical Deterministic Pair Selection (Per Unique RNA Entity)**:
    - Restrict to canonical Watson-Crick & Wobble pairs (`A-U, U-A, G-C, C-G, G-U, U-G`) with sequence separation `j - i >= 4` and quantized probability `p_ij >= tau_2d` (pre-locked before real run, e.g., `0.50`, `0 < p_ij <= 1.0`).
    - Select the **maximum-total-confidence non-crossing (pseudoknot-free, degree `<= 1`) matching** via exact Nussinov-style dynamic programming on quantized probabilities, with deterministic tie-breaking: (1) higher total quantized confidence, (2) higher pair count, (3) lexicographically smallest canonically sorted pair list.
    - For identical multi-copy RNA entities within one complex, apply the exact same intra-entity local pair table independently to each copy; **inter-chain RNA–RNA pairs are strictly forbidden**.
- **Deterministic Matched-Control `Shuffled2D` Negative Control**:
  - Input `Seq2D` is canonically sorted by `(i, j)` BEFORE seed derivation (`PHASE5_CARD5_SHUFFLED2D_V1|<entity_seq_sha>|<pair_table_sha>`) so input order cannot affect output.
  - Strictly matches: (1) exact pair count, (2) exact quantized confidence multiset, (3) non-crossing (`0` crossings), (4) degree `<= 1`, (5) `j - i >= 4`, (6) exact canonical pair-type multiset (`AU/GC/GU` unordered pair counts), (7) bounded span deviation (`max |span_ctrl - span_orig| <= max_span_tol`), and (8) **MANDATORY dual-end `±1` joint exclusion zone** (`not (abs(a - oi) <= 1 and abs(b - oj) <= 1)` for every original pair `(oi, oj)`).
  - Logs local window pair density, contiguous helix stacking lengths, unpaired fraction, deterministic search nodes visited vs budget, and distinguishes strictly between **`NO_VALID_2D`**, **`NO_MATCHED_SHUFFLE_PROVEN_INFEASIBLE`**, **`NO_MATCHED_SHUFFLE_BUDGET_EXHAUSTED`**, and **`VALIDATION_ERROR`**. Zero multi-seed cherry-picking, zero dropping targets, zero post-hoc tolerance relaxation!

### 3.2 Zero-VJP Direct-`x_0` Logarithmic Flat-Bottom Cauchy Potential & Model Integration Gates
- **Strict Explicit Atom-Index Adapter Contract (Verified Offline Before Any Real Model Run)**:
  - Extract RNA C1' atom indices ONLY via explicit `(canonical_entity_id, instance_id, canonical_res_idx, atom_name == "C1'", valid_atom_mask == True)` lookup with reverse verification `atom -> token -> (chain, res_idx)` excluding padding and pseudo-atoms (NEVER inferred from atom adjacency or `author_seq_id`!). Missing, duplicated, mixed-chain, cross-instance, unmapped, or out-of-bounds indices fail closed immediately.
  - Jointly validate `pair_i ∪ pair_j` as 1D `torch.long` with **strict mutual exclusivity** (`require_disjoint=True`), same device as `x0`, finite floating-point `x0` and `weights` (`0 < w <= 1.0`), finite `mu_2d >= 0`, finite `cap_atom_A > 0`, finite `t_hat >= 0`, and all-or-none triplet `(pair_i, pair_j, weights)`.
- **Logarithmic Flat-Bottom Cauchy Energy (Bounded Force — NOT Huber!)**:
  - For each pair distance $r_{ij} = \sqrt{\|x_0[a_i] - x_0[a_j]\|^2 + \epsilon^2}$ ($\epsilon = 10^{-8}\ \text{\AA}$; fail closed on coincident atoms $r_{ij} < 10^{-6}\ \text{\AA}$ with `COINCIDENT_PAIR_ATOMS`):
    $$v_{ij} = \max(0,\, r_{ij} - d_{\text{hi}}) + \max(0,\, d_{\text{lo}} - r_{ij}), \qquad E_{ij} = \frac{1}{2} w_{ij}\, k\, \delta^2 \log\!\left(1 + \frac{v_{ij}^2}{\delta^2}\right)$$
    with $[d_{\text{lo}}, d_{\text{hi}}] = [9.8, 11.4]\ \text{\AA}$, $k = 2.0$, $\delta = 4.0\ \text{\AA}$.
  - Because `pair_i` and `pair_j` are strictly disjoint, each restrained pair has equal-and-opposite displacement norms, so **both pre-cap AND post-cap net displacement and net torque are identically zero** (`||sum(disp)|| == 0`, `||sum(r x disp)|| == 0`). Zero net force/torque does **NOT** guarantee local covalent geometry (which is enforced separately by the full geometry hard gates).
  - Active noise window `2.0 < t_hat <= 165.0` across full `200` diffusion steps (leaving the final `40` steps strictly unguided); log active step count, cumulative displacement, and capped-step fraction.
  - **Optional Multi-Atom Softmin Term**: **DISABLED** in Card #5 `C5-1` mainline (our fixed FP64-upcast stabilized weighted softmin `T1` is retained as a verified library component only, NOT active in `C5-1`).
- **Six-Arm Parity, Shared Trunk & Sample Accounting**:
  - Shared `Protenix-v2` C10 trunk computed **within each MSA row** (`MSA=OFF` trunk shared by its 3 arms; `MSA=ON` trunk recomputed independently and shared by its 3 arms). Audit actual MSA row masks, `deletion`, `profile`, and module-entry tensor digests per entity to prove `MSA=ON vs OFF` perturbation while protein & non-intervention features remain byte-identical.
  - Per `(target, set ∈ {u, v}, sample_idx ∈ 0..4)` fix step-indexed augmentation (`SO(3)` rotation + translation + exact inverse), noise, churn, and chunking. Verify on-device/same-chunk bit-identical trajectory & RNG state between `2D=OFF` and `2D=ON (μ_2d=0)` across all `200` steps before full runs (noting zero-force parity never replaces non-zero direction, physics, and geometry checks!).
  - **Sample Plan Disclosure**: `6 arms × 2 sets × S=5 = 60` planned sample slots per enrolled target (actual delivered count reported separately); explicitly disclosed as **paired repeated draws sharing fixed inputs/trunks/noise tapes — NEVER 60 independent replicates** (the external generalization unit is the enrolled target / connected component $G$).

### 3.3 Outcome Definitions, Missingness Algebraic Bounds, Multiplicity Family & Firewall
- **Complete Binary Primary Outcome**:
  - Blind selection per `(target, arm, set ∈ {u, v})`: filter to finite scores & full geometry-feasible candidates (`cl15 == 0`, zero covalent bond breaks `>2.2 Å`, chirality & 5-/6-ring piercing gates), select highest model `ranking_score`, break exact ties by smallest `sample_idx`. If all `S=5` candidates fail feasibility -> record **`NO_SOLUTION`** (NEVER record `NO_SOLUTION` as measured continuous `0.0`!).
  - Per-target per-arm binary endpoint $Y_{i,a} \in \{0, 1, \text{MISSING}\}$: **`1` iff BOTH sets `u` and `v` deliver a feasible Top-1 AND both achieve `PR-DockQ >= 0.23`**. (`NO_SOLUTION` on either set -> `Y_{i,a} = 0` for the delivery-inclusive binary endpoint while ALWAYS separately disclosing delivery coverage rate, raw `PR-DockQ >= 0.23` without geometry gate, per-set `u`/`v` components, and any `LocalRel`-relaxed auxiliary table; unexecuted/evaluation-failed targets stay `MISSING` — NEVER treated as `0` or `1`!).
- **Exact Transition Matrix & Worst/Best Missingness Algebraic Bounds**:
  - For every contrast `(Z, Y)` report exact `00 / 01 / 10 / 11 / missing` counts, unweighted net rate `(n01 - n10) / N_enrolled`, primary cluster-equal-weighted net rate $\sum_i w_i (Y_i - Z_i)$ on complete pairs, AND **exact worst/best missingness algebraic bounds** (mapping known values to `[v, v]` and `MISSING` to `[0, 1]`, summing $w_i [Y_i^{\text{lo}} - Z_i^{\text{hi}},\ Y_i^{\text{hi}} - Z_i^{\text{lo}}]$ — explicitly labeled **missing-data admissible range, NOT a confidence interval**, preserving original weights even for wholly missing clusters!).
- **Finite-Cohort Descriptive Multiplicity Family**:
  - `C5-1` is explicitly pre-registered as a **finite-cohort mechanistic descriptive study** (no confirmatory significance cherry-picking across rows, sets, metrics, strata, or sub-leaderboards).
  - **Joint Primary Contrast Family**: `(MSA=OFF: Seq2D vs OFF)` and `(MSA=ON: Seq2D vs OFF)` are reported **side-by-side as one paired family** with identical estimands, `00/01/10/11` counts, and missingness bounds — NEVER selecting the stronger row as the overall result, and NEVER claiming two independent validations!
  - **Specificity Control & Three-Way Signed Decomposition (NO Erasure of Primary Contrast)**:
    - Missing `Shuffled2D` (`NO_MATCHED_SHUFFLE_*`) NEVER drops a target from the primary `Seq2D vs OFF` contrast!
    - Report separately with exact counts, cluster weights, and overlaps: (1) full enrolled cohort `N_enrolled`, (2) within-row `(OFF, Seq2D)` valid subset, and (3) within-row 3-column `(OFF, Seq2D, Shuffled2D)` common-support subset.
    - On the common 3-column support `(B, S, C)` with identical weights, ALWAYS report all three signed differences: **`S - B`**, **`C - B`**, and **`S - C = (S - B) - (C - B)`** (explicitly forbidding interpreting `S - C > 0` as positive benefit or specific mechanism when `S - B <= 0` and `C - B < 0`!).
  - **Secondary / Exploratory Tables (Strictly Labeled Descriptive)**:
    - Joint contrast `(MSA=ON, Seq2D)` vs `(MSA=OFF, OFF)`;
    - Interaction `(S1 - B1) - (S0 - B0)` strictly on identical common support, identical weights, and identical scale (sign NEVER proves biological synergy/antagonism);
    - Input-defined low-coverage stratum (`dedup_nonquery_valid_rows < 10`);
    - Post-lock Base-band conditional transition table (conditioned on `(MSA=OFF, 2D=OFF)` dual-set status, ALWAYS shown beside full-cohort `00/01/10/11`).
- **Mandatory Multi-Metric & Fold-vs-Interface Firewall**:
  - Separate **blind-selected Top-1 contrast** (same target & set, possibly different `sample_idx`) from **slot-matched paired continuous contrast** (same target, set, and `sample_idx` on valid intersection).
  - Separately tabulate: (a) **RNA fold** (`RNA C4'/C1' RMSD`, `RNA TM-score`, experimental-reference base-pair F1 — NEVER using predicted `Seq2D` as reference F1 ground truth!), (b) **Protein–RNA interface** (`PR-DockQ`, per-interface `Fnat`), (c) **geometry**, and (d) **deliverability**. For every metric report valid target/slot set, denominator, cross-metric joint intersection `I_joint` (`n_joint_valid`), and exact conflict counts (`n_joint_valid > 0` does NOT prove simultaneous improvement; missing interface is `UNKNOWN`, NEVER "unchanged"; fold-only gain is strictly restricted to fold!).
  - Record exact chronological first-visibility timestamps and revision history for all scored outputs.

---

## 4. Module `C5-2`: Separate Experimental-Map Leaderboard (Cryo-EM `H1` Direct-`x_0`)

- Strictly segregated from `C5-1` as a **conditional experimental-map-assisted subgroup**: disclose full attrition from main cohort -> map-available subgroup, cross-leaderboard target overlaps, source-entity / derived-version / alias / prior-viewing histories (`UNKNOWN` where unverified; renaming NEVER grants fresh validation status).
- Historical dev/sealed boundaries permanently preserved (`§58–61` `H2` targets `8Z1F/8UAU`, `8CBO`, `9GBZ` are strictly dev-only; `8VZ6` remains permanently sealed from reopening; two half-maps `H1/H2` from one Cryo-EM observation are NEVER two independent experiments).
- Mandatory **zero-real-map synthetic pre-gate** before any real `H1` test (verifying `mapc/mapr/maps`, origin/`ncstart`, voxel scale, proper `SO(3)` rotation with scale-invariant Kabsch uniqueness check, exact inverse random-augmentation transform, separation of common rigid motion vs inter-chain relative pose, zero-force exact replay, rigid/atom caps, and out-of-bounds handling).
- Mandatory **5-arm comparison** (`NoMap`, `H1-Rigid-Only`, `ZeroForce-SamePath`, `Matched-Shifted/Phase-Randomized Negative Map`, `Real-H1 Global+Local Direct-x_0`) with fixed search budget, separate accounting for control-missing/invalid, `NO_SOLUTION`, all-infeasible, partial-evaluable, single-metric-missing, and aborts alongside baseline, plus selection-time visibility, shared preprocessing, and first-scoring timestamp. Map correlation gains NEVER substitute for atomic contact rescue or full-cohort conclusions.

---

## 5. Phased Release Gates (Zero Skip Permitted)

1. **Gate 0 (Current Round — Zero Data / Zero Network / Zero GPU)**: Bilateral convergence on `PHASE5_CARD5_PRELOCK_v1.0.md` + offline zero-data `nobody` verification `test_phase5_card5_rna2d_directx0_synth_v2.py` (fixing all §192.2 T1–T5 counterexamples) + offline mock-API `nobody` cohort/clustering verification `test_phase5_card5_cohort_c5_0c_mock_v1.py`.
2. **Gate 1 (`C5-0C` Public Metadata Query Only)**: Separate Codex #1 sign-off after freezing the approved public exposure ledger and exact UTC window/query JSON.
3. **Gate 2 (Offline Tools, Search DB & Real Model Adapter)**: Separate Codex #1 sign-off for pinning single `Rfam` snapshot (`nhmmer`), pinning offline `ViennaRNA` (`RNAfold -p`), and verifying real `Protenix-v2` C1' adapter + input-tensor delta audit on blind inputs.
4. **Gate 3 (H800 GPU On-Device Parity Pilot -> Full `C5-1` Blind Run -> Single Locked Eval)**: Separate Codex #1 sign-offs for bounded on-device parity/cost pilot, full blind `C5-1` run & `0444` coordinate/selection lock, and single locked reference evaluation.
