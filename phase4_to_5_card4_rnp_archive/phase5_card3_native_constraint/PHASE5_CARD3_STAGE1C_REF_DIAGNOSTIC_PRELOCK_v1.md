# Phase 5 Card #3 Stage-1C Pre-Lock v1: Controlled Single-Shot Reference Diagnostic Evaluation of Frozen `Boltz-2 ContactConditioning` Coordinates (`9N9C set u`)

> **Status & Authorization Gate (STRICT PRE-LOCK ONLY — ZERO REFERENCE ACCESS AUTHORIZED YET)**:
> - **Pre-Visibility Timestamp**: Drafted and frozen **BEFORE** any opening, reading, or scoring of `9N9C` native coordinates (`9N9C-assembly1.cif.gz`) or Card #2B dev packet-label decoding (`stage1_sealed_manifest.json`) against frozen `Boltz-2` Stage-1 predictions (`eba29164...`).
> - **Authorization Boundary**: Freezing this Pre-Lock authorizes **ONLY** protocol cross-review by **Codex #1** and **Codex #2**, followed by implementing the standalone evaluator script and running its **offline, pure-CPU, zero-reference synthetic verification suite (`--smoke_test`, `nobody` UID 65534, `CUDA_VISIBLE_DEVICES=''`, network-blocked)**. **NO reading of `9N9C-assembly1.cif.gz`, `eval_sealed_2b/stage1_sealed_manifest.json`, or any sealed holdout (`late >= 2025-07-01`) is authorized until BOTH Codex #1 and Codex #2 complete cross-review and explicit execution sign-off is granted.**
> - **Non-Retroactive & Evidentiary Boundaries (Mandatory per Codex #1 §142 & Codex #2 §83/§85)**:
>   1. Stage-1's formal blind verdict **`STOP_AT_BLIND_DIAGNOSTIC`** (`3339f7db`, closure chain `3fc70c08 + 0df269db + d496d9a3`) and Stage-1B's **`CONVERGED` Pattern C / Mixed** closure (`PHASE5_CARD3_STAGE1B_CLOSURE_REPORT_v1.md`) remain permanently unmodified.
>   2. `9N9C` is **1 previously exposed dev target** (used in Phase 5 Card #2B Stage-1/1b/1c and Card #3 Stage-1/1B). Independent validation units = **`0`** (current exposed individuals = **`1`**, max independent units = **`1`**, unexposed independent validation targets = **`0`**). Multiple packets (`4`), mirrors (`2`), and diffusion samples (`5`) do **NOT** expand independent target sample size (`N_targets = 1`).
>   3. **Model Cutoff / Contamination Accounting**: Local `boltz2_conf.ckpt` (`090e82ac...`, `epoch=37, global_step=23750`) has **NO verifiable training-date cutoff** in checkpoint metadata (`training_cutoff = UNKNOWN`; release/availability date != verified training inclusion cutoff). Therefore Stage-1C makes **NO prospective generalization claim, NO training-cutoff attribution, NO cross-model superiority claim (`Boltz-2` vs `Protenix-v2`), and NO assumption that `Boltz-2` `U` has `DockQ == 0`**.
>   4. **Strict Separation from Sealed Holdout**: All `late >= 2025-07-01` directories, `8ZQ9`/`8CBO` references, and any non-`9N9C` references remain strictly **UNTOUCHED** (`forbidden`).

---

## 1. Scientific Question & Diagnostic Decision Matrix (No Confirmatory Claim)

Frozen Stage-1 (`eba29164`) + Stage-1B (`a294b623`) established that force-free native `Boltz-2 ContactConditioning` (`d_upper = 18.0 Å, force = False`) produces a strong blind Huber loss reduction (`+20.34%` pooled vs `B`, `+53.68%` on `pkt_01`, `+17.54%` over fixed-marginal mismatch `W`) without covalent/chiral/planarity collapse, accompanied by shared `C`/`W` intra-RNA close-contact elevation and shared RNA local-to-global conformational drift (`18.6–19.8 Å` full-chain vs `U`).

**Stage-1C asks ONE strictly bounded mechanistic direction question on the already-frozen `eba29164` coordinates (`9N9C set u`, zero re-inference, zero GPU)**:
> Relative to matched-noise unconditioned (`U`), background-only (`B`), and fixed-marginal mismatch (`W`) controls, did force-free native `Boltz-2 ContactConditioning` move `9N9C`'s protein–RNA interface **toward** or **away from** the native crystal complex (`PR DockQ` & components), and did the observed RNA conformational drift **improve**, **preserve**, or **degrade** native internal RNA fold (`RNA TM-score`, `RNA lDDT`, `RNA Kabsch RMSD`)?

### 1.1 Pre-Locked Diagnostic Interpretation Buckets (Exploratory Decision Guidance Only — Not Confirmatory Proof)
Because Stage-1C evaluates `N_targets = 1` exposed target (`9N9C`) with `training_cutoff = UNKNOWN`, outcomes strictly guide internal project prioritization (Option B multi-target / RNA-MSA vs Option C post-relaxation vs stopping) and are NEVER confirmatory:
- **Bucket D1 (`DIRECTIONAL_POSITIVE_CANDIDATE_FOR_MULTITARGET`)**: On primary `PR_DockQ_equal2` (and verified not driven by a single outlier noise slot or single packet extreme under leave-one-out checks, AND positive on decoded `Clean` stratum in §5.2), `C - B > 0` AND `C - W > 0` consistently across leave-one-noise-out (`5/5` same sign) without severe internal RNA fold collapse relative to `B` (`Δ_RNA_TM(C - B) >= -0.05` and `Δ_RNA_lDDT(C - B) >= -0.05`). *Project action*: justifies designing a blind multi-target + RNA-MSA Stage-2 protocol (Option B) before investing in Boltz-8013 `LocalRel v2`.
- **Bucket D2 (`GENERIC_PERTURBATION_OR_NO_PAIRING_SPECIFICITY`)**: Both `C` and `W` shift similarly vs `B` (or `C - W <= 0` on decoded `Clean` stratum), indicating generic conditioning perturbation rather than pairing-specific interface guidance. *Project action*: retain negative/mixed diagnosis; do NOT substitute clash relaxation (`LocalRel v2`) for missing directional interface evidence.
- **Bucket D3 (`MIXED_OR_SINGLE_SLOT_DRIVEN_OR_RNA_DEGRADED`)**: Positive interface signal exists only in a single packet/noise extreme, reverses under leave-one-out, or comes with substantial internal RNA fold degradation (`Δ_RNA_TM(C - B) < -0.05` or `Δ_RNA_lDDT(C - B) < -0.05`). *Project action*: document mixed/negative outcome transparently; prioritize diagnosing RNA fold stabilization (e.g., RNA MSA) rather than claiming rescue.
- **Bucket D4 (`DIRECTIONAL_NEGATIVE_OR_NULL`)**: `C - B <= 0` on primary `PR_DockQ_equal2` (both overall and decoded `Clean` stratum). *Project action*: document negative directional outcome; do NOT proceed to multi-target expansion with this unmodified recipe.

---

## 2. Provenance, Frozen Input Bindings & Permanent Quarantine Rules

### 2.1 Frozen Upstream Artifacts (Verified by SHA-256 Before Reading Any Reference)
1. **Stage-1 Blind Frozen Bundle** (`stage1_9N9C_u_boltz2_blind_locked_v1/`):
   - `PUBLISH_MANIFEST.json`: `229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275`
   - `stage1_9N9C_u_boltz2_blind_lock.json`: `3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8`
   - `stage1_9N9C_u_boltz2_raw_coords.pt`: `eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef` (`18` formal arms × `[5, 8032, 3]` FP32; `16` unique tensor SHA groups)
   - `r2_repeat_excluded_coords.pt`: `d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962` — **PERMANENTLY QUARANTINED** (hashed for untouched integrity verification ONLY; **NEVER** loaded for scoring or included in any table!).
2. **Stage-1B Frozen Topology & Audit Bundle** (`stage1b_9N9C_u_blind_intrinsic_geom_v1/`):
   - `PUBLISH_MANIFEST.json`: `8c26c94796b67e787be0f18684125379ff3575874e60caa27842854293293364`
   - `boltz2_9n9c_8013_ref_free_topology.json`: `6070a994f13f8305dcaa7e4b385bd27a7616930d779e09e0a3a6895df39235b2` (`8,013` valid heavy atoms, `823` tokens: `asym_id 0, 1` = `365 aa` protein homodimer, `asym_id 2` = `93 nt` RNA)
   - `stage1b_9N9C_u_intrinsic_geom_audit.json`: `a294b623348dafcd4c8c8a4aa62c282417a23b83f72afeb4194299ddb5a67799` (supplies exact `16` unique-group mapping & blind geometry cross-checks)
3. **Public Blind Input Anchors**:
   - `9N9C_blind_packets.json`: `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4` (selected `pkt_01, pkt_03, pkt_04, pkt_06`)
   - `stage1_public_packet_summary.json`: `28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3`
   - `blind_inputs_manifest_v2.json`: `1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac` (`9N9C` entity sequences: `entity 0` protein `365 aa × 2`, `seq_sha256=6fdc57ce...`; `entity 1` RNA `93 nt × 1`, `seq_sha256=7cfa2e16...`)
4. **Target Reference & Optional Dev-Packet Label Source (ONLY Accessed After Explicit Execution Sign-Off)**:
   - **Native Structure (Single Allowed Reference File)**: `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/refs_asm1/9N9C-assembly1.cif.gz` (already unsealed exposed dev target BA1 mmCIF; its exact byte SHA-256 is recorded at authorized runtime inside the Stage-1C output manifest — NOT read during pre-lock or smoke).
   - **Dev Packet-Label Manifest (Card #2B Already-Unblinded Dev Manifest — Strictly Scoped to `9N9C`'s 4 Opaque IDs ONLY)**: `RFM_rnp_exec/phase5_card2b_sparse_tfg/eval_sealed_2b/stage1_sealed_manifest.json` (pre-locked SHA-256 `4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b` from public summary `28df4390...`). Used strictly for Layer-2 secondary packet-identity stratification (`pkt_01/03/04/06 -> (P1/P2, Clean/Contam20/PermNull)`) and Card #2B `±2 / ±4` `Fnat_unrestrained` risk sets; **ZERO access to `8ZQ9`, `8CBO`, or any `late >= 2025-07-01` file**.
   - **Read-Only Non-Mutation Barrier**: Before opening any input and again inside the post-write verifier prior to atomic `0444` commit, snapshot and verify unchanged `stat/size/SHA-256` of all 4 Stage-1 files and all 3 Stage-1B files. Reject `python -O` (`not __debug__`), reject overwriting existing output directories, and enforce runtime network hard-block.

### 2.2 Cumulative Attempt & Exposure Accounting (per Codex #2 §83/§85)
All prior attempts on `9N9C` in this project are logged transparently:
- Phase 5 Card #2B Stage-1 (`f7ebe4d6` / `0d80ced6` FAIL), Stage-1b (`53320ce1` / `85be3acd`), Stage-1c (`18692c4f` / `708b9793`, `86d492e1` + `84f0bdab`) — diffusion VJP on `Protenix-v2` (retired);
- Phase 5 Card #2C Stage-0/1a/1b — frozen `Protenix-v2` trunk `Δz` probe (closed null);
- Phase 5 Card #3 Stage-0 (`6603e6f3`), Stage-1 (`3339f7db` `STOP_AT_BLIND_DIAGNOSTIC`), Stage-1B (`a294b623` `CONVERGED` Pattern C / Mixed) — local `Boltz-2` (`boltz2_conf.ckpt`, `training_cutoff = UNKNOWN`).
- **Stage-1C** is Exploratory Reference Diagnostic Attempt #1 on frozen `Boltz-2 ContactConditioning` coordinates (`eba29164`, pre-visibility lock frozen BEFORE any `Boltz-2` vs `9N9C` reference comparison).

---

## 3. A Priori Coordinate, Atom, Residue & Homomer Chain-Mapping Specification

### 3.1 Predicted Structure Reconstruction (`eba29164` + `6070a994`)
- Extract ONLY the `n_valid_atoms = 8,013` valid prefix (`coords[s, :8013, :]`, cast to FP64 for numerical stability; verify strictly finite and trailing padding `8013..8031` excluded).
- Deterministic mmCIF serialization from `6070a994`:
  - `asym_id = 0` -> chain `A` (protein copy 0, `res_idx_0b = 0..364` -> `label_seq_id = seq_id = 1..365`);
  - `asym_id = 1` -> chain `B` (protein copy 1, `res_idx_0b = 0..364` -> `label_seq_id = seq_id = 1..365`);
  - `asym_id = 2` -> chain `C` (RNA chain, `res_idx_0b = 0..92` -> `label_seq_id = seq_id = 1..93`);
  - Heavy atoms only (`elem_z > 1`, `H` excluded); exact CCD atom names and elements from `6070a994` (`Z -> element symbol`), `occupancy = 1.0`, `B_iso = 20.0`, `altloc = '.'`, `entity_type = Polymer`.

### 3.2 Native BA1 Structure Cleaning & Residue/Atom Correspondence Rules
Applied deterministically to `9N9C-assembly1.cif.gz` (and to synthetic CIFs in offline `--smoke_test`):
1. **Model & Polymer Filter**: Model `"1"` only; `_atom_site.group_PDB == "ATOM"` and polymer chains matching the 2 expected entities (`proteinChain` `len=365, count=2`; `rnaSequence` `len=93, count=1`) verified via `_entity_poly.pdbx_seq_one_letter_code_can` exact match against `blind_inputs_manifest_v2.json`. Non-polymer ligands, ions, waters, and `HETATM` solvent are excluded.
2. **Altloc & Hydrogen Handling**: Drop hydrogens (`type_symbol == "H"` or `"D"`). For atoms with alternate locations, keep `label_alt_id ∈ {".", "?", "A"}` (first encountered per `(label_asym_id, label_seq_id, label_atom_id)` if duplicate, recording total dropped altlocs and modified/substituted residues transparently!).
3. **Modified / Substituted & Missing Residues**:
   - Residue correspondence between native and predicted chains is anchored strictly by **`_atom_site.label_seq_id` (`1..L_entity`)** mapped to predicted **`res_idx_0b + 1` (`1..L_entity`)**!
   - Fail-closed sequence consistency audit: for every resolved canonical residue, assert exact 1-letter match against `blind_inputs_manifest_v2.json` sequence (`res_1based - 1`). If a native polymer residue is a non-canonical modification (`MSE` / modified nucleotide with `group_PDB == "HETATM"` inside `_entity_poly`), log its exact `(label_asym_id, label_seq_id, comp_id, present_backbone_atoms)` explicitly in `native_structure_audit` without silent dropping or shifting `label_seq_id`!
   - Unresolved / missing native residues (missing `CA` for protein, or missing `C3'` / `C1'` for RNA) are excluded from the residue intersection set (`matched_res_ids`), with exact `n_native_resolved`, `n_pred_total`, `n_matched_intersection`, and `coverage = n_matched / n_pred_total` recorded for every chain and every metric!
4. **Native Polymer Chain Ordering**: Let the two native protein chains (entity `0`) be sorted lexicographically by `label_asym_id` as `(N_p1, N_p2)`, and the single native RNA chain (entity `1`) as `N_r`. Record exact `label_asym_id -> auth_asym_id` mapping and assert uniqueness (`len(set(auth_asym_id)) == 3`).
5. **Native Clean CIF for `DockQ 2.1.3`**: Written deterministically using `label_asym_id` (or exact `auth_asym_id` with explicit verified 1-to-1 correspondence — specifically, keep `write_clean_native_ba1_cif` clean heavy-atom polymer chains using `gemmi` and verify exact chain ID bijection between `gemmi` chains and `MMCIF2Dict` `label_asym_id` / `auth_asym_id`, failing closed on any ambiguity!).

### 3.3 Single Global Within-Entity Homomer Bijection Rule (Zero Cherry-Picking!)
Because `9N9C` has exactly 2 identical protein chains `(N_p1, N_p2)` and 1 RNA chain `N_r`, there are **EXACTLY TWO** legal within-entity global chain bijections:
- **`M0` (Identity)**: `{N_p1 -> A, N_p2 -> B, N_r -> C}`
- **`M1` (Swapped)**: `{N_p1 -> B, N_p2 -> A, N_r -> C}`

**Mandatory Enforcement Rules**:
1. Run official **`DockQ 2.1.3`** (`alphalink2_t22` Python worker calling `DockQ.DockQ.run_on_all_native_interfaces(pred_model, native_model, chain_map=cm, capri_peptide=False)`) explicitly on **BOTH `M0` and `M1`** for each of the `80` unique structures (and verify `get_all_chain_maps` contains no illegal cross-entity map).
2. **Primary Frozen Global Selection Rule (`PRIMARY_MAP_RULE = PR_EQUAL2_GLOBAL_BIJECTION`)**:
   - Compute the equal-weight 2-PR-interface mean DockQ under each global bijection `cm ∈ {M0, M1}`:
     $$Q_{\mathrm{PR}}(cm) = \tfrac{1}{2}\Big(\mathrm{DockQ}(N_{p1}:N_r;\, cm) + \mathrm{DockQ}(N_{p2}:N_r;\, cm)\Big)$$
     (Both native PR interfaces `N_p1:N_r` and `N_p2:N_r` MUST be present and finite; if either is missing/NaN, mark the structure `primary_valid = False`, NEVER silently divide by 1 or impute `0`!)
   - Select **ONE single global bijection `cm* ∈ {M0, M1}`** per structure maximizing $Q_{\mathrm{PR}}(cm)$, with **exact deterministic tie-breaking** (tolerance `1e-12`):
     1. Higher $Q_{\mathrm{PR}}(cm)$ (margin `> 1e-12`);
     2. Higher full-BA1 `total_dockq(cm)` across all native interfaces including `N_p1:N_p2` (margin `> 1e-12`);
     3. Higher mean PR `fnat(cm)` (margin `> 1e-12`);
     4. Lower mean PR `iRMSD(cm)` (margin `> 1e-12`);
     5. Lexicographically `M0`.
   - **Strict Consistency Constraint**: Under the primary table, **ALL** reported interface metrics (`N_p1:N_r`, `N_p2:N_r`, `N_p1:N_p2`) AND protein-chain monomer/dimer metrics (`N_p1`, `N_p2`) AND `Fnat_unrestrained` for that structure MUST use that **ONE single `cm*`** — NEVER choosing `M0` for one interface/metric and `M1` for another!
3. **Mandatory Global-Mapping Sensitivity Checks (All Pre-Locked & Reported Side-by-Side)**:
   - **`S_MAP_1` (Full-BA1 `total_dockq` selection)**: Report exact disagreement count out of `80` structures between `argmax Q_PR` and `argmax full_BA1_total_dockq` (`DockQ 2.1.3` stock default), plus full contrast table under `full_BA1_total_dockq` selection.
   - **`S_MAP_2` (Fixed `M0` without per-structure swapping)** and **`S_MAP_3` (Fixed `M1` without per-structure swapping)**: Report complete contrast tables under FIXED `M0` and FIXED `M1` across all arms, AND report `M0 / M1` selection frequencies per arm (`U, B, C_A, C_B, W_A, W_B`) to diagnose whether copy-A vs copy-B restraints induce systematic copy preference!

---

## 4. Pre-Locked Metrics: Separating Interface Docking vs Internal RNA/Protein Folding

All `16` unique coordinate groups × `5` samples = **`80` unique structures** are scored **EXACTLY ONCE**, cached by `(unique_coord_group_id, sample_idx, coord_sha256)`, and deterministically mapped back to all **`90` formal slots** (`18` arms × `5`). Cross-check exact equality on duplicate groups `(pkt_06__W_A == pkt_01__C_A)` and `(pkt_06__W_B == pkt_01__C_B)`.

### 4.1 Primary Endpoint Family — Protein–RNA Interface Docking (`DockQ 2.1.3`)
- **Primary Estimand Endpoint**: **`PR_DockQ_equal2`** = equal-weight mean of `DockQ 2.1.3` across the **2 native PR interfaces** `(N_p1:N_r, N_p2:N_r)` under the single global bijection `cm*`.
- **Mandatory Per-Interface & Component Decomposition** (stored for EVERY slot and summarized per arm/packet):
  - For each PR interface `N_p1:N_r` and `N_p2:N_r` separately AND equal-weight mean: `DockQ`, `fnat`, `fnonnat`, `iRMSD`, `LRMSD`, `F1`, `clashes`, `nat_contacts_total`, `aligned_interface_coverage` (fraction of native interface residues aligned by DockQ), plus DockQ 3-term decomposition (`fnat/3`, `irmsd_term/3`, `lrmsd_term/3`);
  - Secondary homodimer PP interface (`N_p1:N_p2`): `DockQ`, `fnat`, `iRMSD`, `LRMSD` under the SAME `cm*` (explicitly excluded from `PR_DockQ_equal2`!).
  - CAPRI threshold counts (`DockQ >= 0.23` Acceptable, `>= 0.49` Medium, `>= 0.80` High) reported purely descriptively (NOT a post-hoc tuned gate).
  - Exact native-contact recall (`PR heavy-atom <= 5.0 Å`) AND **Card #2B `Fnat_unrestrained`** (`Fraction` exact rational arithmetic under per-packet `±2` and `±4` sequence masks excluding `C(p)` endpoints, reported BOTH pooled contact-weighted AND interface-equal, plus `precision_unrestrained` with explicit `TP+FP == 0` undefined tracking!).

### 4.2 Secondary Endpoint Family — Internal RNA Folding & Protein Folding (Explicitly Separated From Docking!)
Because `RNA` has only `1` chain (`N_r -> C`), internal RNA fold metrics are **100% independent of `M0/M1` homomer swapping** and **100% independent of protein–RNA docking pose**!
1. **Sequence-Aligned Internal RNA `TM-score` (Pure-Python Deterministic Exact Implementation Matching `USalign/param_set.h` RNA `d0`)**:
   - **Why pure-Python sequence-aligned TM-score**: Local `USalign` binary fails on host glibc (`GLIBCXX_3.4.32 / GLIBC_2.38` missing), AND sequence-independent alignment would allow residue-register shifts on same-sequence RNA. For fixed residue-to-residue correspondence (`label_seq_id` intersection `I_RNA` of size `N_aln`), we implement exact proper Kabsch (`det(R) = +1`) TM-score maximization directly in FP64 Python/NumPy:
     $$\mathrm{TM}_{\mathrm{RNA}}(L_{\mathrm{norm}}) = \max_{R \in \mathrm{SO}(3),\, t \in \mathbb{R}^3} \frac{1}{L_{\mathrm{norm}}} \sum_{k \in I_{\mathrm{RNA}}} \frac{1}{1 + \left(\frac{\|R x_k + t - y_k\|_2}{d_0(L_{\mathrm{norm}})}\right)^2}$$
     using the exact `USalign/param_set.h` (`parameter_set4final_C3prime`) RNA scale:
     $$d_0(L) = \begin{cases} 0.3 & L \le 11 \\ 0.4 & 11 < L \le 15 \\ 0.5 & 15 < L \le 19 \\ 0.6 & 19 < L \le 23 \\ 0.7 & 23 < L < 30 \\ 0.6\sqrt{L - 0.5} - 2.5 & L \ge 30 \end{cases}$$
   - **Deterministic Multi-Start Iterative Superposition Optimizer (Matching `TMscore.cpp` fragment-seed protocol)**:
     - Evaluate all contiguous fragment initializations of lengths `L_frag ∈ {N_aln, N_aln//2, N_aln//4, N_aln//8, 12, 8, 4}` (deduplicated, `>= 4`, step `1`), iterating weighted/thresholded Kabsch refinement (`d_cut = d0_search = clamp(d0, 4.5, 8.0)`, expanding `d_cut + 0.5` if `< 3` pairs) plus `1/(1+(d/d0)^2)` iteratively-reweighted Kabsch refinement until convergence (strictly deterministic, zero RNG, monotonic non-decreasing objective check, verified in `--smoke_test` on exact identity `= 1.0`, random rigid SO(3) invariance `<= 1e-12`, chiral reflection rejection `det=+1`, known fragment-shift recovery vs global Kabsch!).
   - **Fixed Primary & Sensitivity Definitions (Zero Ambiguity)**:
     - **Primary `RNA_TM_C3p_Lnat`**: Atom = **`C3'`** (standard RNA TM-score / CASP / US-align RNA atom), comparison set = all native-resolved residues with `C3'` present in both native and predicted (`I_RNA_C3p`), normalization length **`L_norm = N_native_resolved_C3p`**.
     - **Sensitivity 1 `RNA_TM_C3p_Lfull93`**: Same `C3'` set, normalized by full input sequence length **`L_norm = 93`** (penalizes any unmodeled native residues explicitly if `N_native_resolved < 93`).
     - **Sensitivity 2 `RNA_TM_C1p_Lnat`**: Atom = **`C1'`** (matching Stage-1/1B backbone trace & lDDT atom), comparison set `I_RNA_C1p`, **`L_norm = N_native_resolved_C1p`**.
2. **Superposition-Free Internal RNA `lDDT`**:
   - **Primary `RNA_lDDT_C1p`**: Atom = **`C1'`** (matching Phase 5 Card #1/#2A `compute_lddt_pair`), inclusion cutoff `15.0 Å` (`d_ref > 1e-6`), thresholds `(0.5, 1.0, 2.0, 4.0) Å`, on `I_RNA_C1p`, recording exact `n_matched_residues` and `n_ref_pairs`.
   - **Sensitivity `RNA_lDDT_C3p`**: Same definition on **`C3'`** (`I_RNA_C3p`).
3. **Internal RNA Kabsch RMSD & Multi-Scale Window RMSD vs Native**:
   - Proper `det=+1` Kabsch `RMSD` on `C3'` and `C1'` (`full` + sliding windows `L=5, 9, 15, 25` median RMSD vs native, directly answering whether the `3.1–3.5 Å` `L9` shift observed in Stage-1B moved local RNA motifs *closer to* or *farther from* native!).
   - Explicit **chirality mirror check** (`rmsd_det_pos1` vs `rmsd_det_neg1`) on RNA and both protein chains.
4. **Internal Protein & Homodimer Fold Metrics (Under Same Global `cm*`)**:
   - `Prot_lDDT_CA` (equal-weight mean of `N_p1` and `N_p2`, `15.0 Å` cutoff, `0.5/1/2/4 Å`), per-chain `Prot_RMSD_CA` (`N_p1`, `N_p2`), and **Homodimer combined `CA` RMSD (`N_p1 + N_p2` superposed jointly under `cm*`)**, explicitly separating monomer rigidity from dimer quaternary accuracy!
5. **RNA-Superposed-on-Protein Docking-Pose Diagnostic (Directly Separating Docking Pose from Internal RNA Fold!)**:
   - Under `cm*`, superpose predicted homodimer `N_p1 + N_p2` (`CA`) onto native homodimer `N_p1 + N_p2` (`CA`), then measure the resulting unsuperposed **RNA `C3'` / `C1'` ligand RMSD** and **RNA COM distance error (`Å`)** in the protein frame! Together with internal `RNA_TM_C3p_Lnat`, this cleanly orthogonally decomposes **internal RNA folding** vs **protein-frame RNA placement**.

---

## 5. Complete Primary Estimands, Paired Contrasts, Negative-Control Exchangeability & Packet-Identity Stratification

### 5.1 Complete Primary Estimand Specification (Satisfying Codex #2 §85)
- **Target Population & Unit**: Already-exposed single dev target `9N9C` (`set u`, `N_targets = 1`, `N_indep_unexposed = 0`). Elementary paired unit = `(packet p, noise_idx s)` for `p ∈ {pkt_01, pkt_03, pkt_04, pkt_06}`, `s ∈ {0, 1, 2, 3, 4}` (`20` paired cells; NOT `20` independent targets!).
- **Mirror-Averaging Rule (Exact Match to Stage-1/1B)**:
  - For every metric $M$ and cell $(p, s)$: $M_C(p, s) = \tfrac{1}{2}\big(M(C_A(p, s)) + M(C_B(p, s))\big)$ and $M_W(p, s) = \tfrac{1}{2}\big(M(W_A(p, s)) + M(W_B(p, s))\big)$; $M_U(s)$ and $M_B(s)$ share exact noise index $s$.
  - **Forbidden**: NEVER take `max(C_A, C_B)` or `best-of-5` across `s` as primary, NEVER pick arms or maps post-hoc by reference score, NEVER treat `C_A, C_B` as 40 independent units.
- **Primary Endpoint & Comparison Direction**:
  - Primary endpoint: `PR_DockQ_equal2` (higher = better).
  - **Two Co-Primary Contrasts (Same Noise Index `s`)**:
    1. **`Δ_CB = C - B`** (effect of injecting `K=5` `CONTACT(18 Å)` entries vs zero-contact `UNSELECTED` background `B`);
    2. **`Δ_CW = C - W`** (pairing-specificity effect of `C(p)` vs fixed-endpoint-marginal zero-overlap mismatch `W(p)`).
  - **Mandatory Ancillary Contrasts (Reported Alongside)**: **`C - U`**, **`B - U`** (background-flip shift), **`W - B`** (generic perturbation shift of mismatch control vs background), **`W - U`**, per-mirror **`C_A, C_B, |C_A - C_B|, W_A, W_B, |W_A - W_B|`**, plus **blind-selector `fixed_top1_idx_U` (`s = argmax conf_base_U_full_U`)** secondary readout (pre-locked in Stage-1 `3339f7db` BEFORE seeing any reference!).
- **Weighting, Completeness & Missingness Handling**:
  - Per-packet 5-sample mean -> equal-weight 4-packet pooled mean (and stratified means in §5.2).
  - Report **both complete-case counts (`n_valid / n_expected`) and observed-subset means** side-by-side; if ANY cell is missing/invalid (`primary_valid == False`), `complete_mean = null` (NEVER silent drop or zero-imputation!).
- **Uncertainty & Leverage / Sensitivity Reporting (Appropriate for `N_targets = 1` — No Fake Inter-Target p-Values!)**:
  - Because `s=0..4` share one target and `pkt_01..06` share one complex + noise tape `s=0..4`, we explicitly **FORBID** claiming classical `i.i.d.` target-level `p`-values across the `20` cells.
  - Instead, quantify stability and single-slot/single-packet leverage via:
    1. Exact per-cell win/tie/loss counts (`+/0/-` out of `20` cells, and out of `5` samples per packet);
    2. **Leave-one-noise-index-out (`LONO`, 5 subsets dropping each `s ∈ {0..4}`)** min/max/sign-consistency of every contrast;
    3. **Leave-one-packet-out (`LOPO`, 4 subsets dropping each `p ∈ {pkt_01, pkt_03, pkt_04, pkt_06}`)** min/max/sign-consistency;
    4. Exact **top-1 single-cell leverage share** (`max_cell |Δ_cell| / |Σ Δ|`) so any single-slot-driven mean is exposed immediately (cf. Codex #2 §85 `8CBO v P1 s0` lesson).

### 5.2 Mandatory Disclosure on `W` Exchangeability & Pre-Locked Decoded Packet-Identity Stratification
- **Critical Pre-Visibility Structural Finding (Deduced Purely From Blind Files `260d0a8d`, `28df4390`, `a294b623`!)**:
  - `9N9C_blind_packets.json` (`260d0a8d`) contains **6** `K=5` PR packets (`{P1, P2} × {Clean, Contam20, PermNull}`), and Stage-1 blindly ran the first 4 opaque IDs (`pkt_01, pkt_03, pkt_04, pkt_06`).
  - Stage-1B already verified blindly that **`W(pkt_06) == C(pkt_01)`** (identical coordinates and identical 5 pairs), which mathematically proves `pkt_01` and `pkt_06` share the **exact same 5 protein + 5 RNA endpoints** (i.e., a `Clean <-> PermNull` or identical-marginal pair from the same packet draw)!
  - **Consequence for Exchangeability & Interpretation**:
    1. `W(p)` is a **fixed-marginal mismatch control** with identical endpoint multisets to `C(p)` (so `W` still retains the 5 protein + 5 RNA marginal endpoint identities as residual information, and is NOT an uninformative random-residue null!).
    2. Even more critically, because `{pkt_01, pkt_03, pkt_04, pkt_06}` is a blind 4-of-6 draw from `{Clean, Contam20, PermNull}`, **naively pooling all 4 opaque packets averages native-contact packets (`Clean`) together with decoy packets (`PermNull`) and 20%-decoy packets (`Contam20`)**, AND on a `PermNull` packet `W(p)` can literally be a `Clean` packet (inverting `C - W`!)!
- **Pre-Locked Two-Layer Reporting Solution (Zero Post-Hoc Re-Grouping!)**:
  - **Layer 1 (Opaque 4-Packet Table — Pure `9N9C-assembly1.cif.gz`, Zero Sealed-Manifest Dependency)**:
    - Full `4`-packet table (`pkt_01, pkt_03, pkt_04, pkt_06` individually + 4-packet equal-weight + LONO + LOPO) AND, directly from `9N9C-assembly1.cif.gz`, the **exact native copy-symmetric `(CA, C1')` distances and native `<= 18.0 Å` satisfaction count (`/5`)** of every `C(p)` and every `W(p)`!
  - **Layer 2 (Pre-Locked Decoded Packet-Identity Stratification via `stage1_sealed_manifest.json` `4cd5ed2c`, `9N9C` ONLY)**:
    - Decode ONLY `9N9C`'s 4 opaque IDs `{pkt_01, pkt_03, pkt_04, pkt_06}` into their pre-existing Card #2B `(packet_set ∈ {P1, P2}, arm_type ∈ {Clean, Contam20, PermNull})` labels (verifying exact SHA `4cd5ed2c...` on first read and exact consistency with native `<= 18.0 Å` restraint counts!).
    - Report stratified contrasts **`C - B`**, **`C - W`**, **`C - U`**, **`W - B`** separately for each present decoded stratum (**`Clean`**, **`Contam20`**, **`PermNull`**), PLUS **cross-packet `Clean - PermNull`** (when both exist within the same `P1/P2` draw among the 4 run packets!) and Card #2B exact-rational **`Fnat_unrestrained`** (`±2` and `±4` masks)!
  - **Compound-Difference Non-Attribution**: Differences between `Boltz-2` (`U`) and earlier `Protenix-v2` runs involve different architectures, weights, unknown training cutoffs, and feature pipelines — Stage-1C reports **NO** cross-model superiority claim (`Boltz-2` vs `Protenix-v2`).

---

## 6. Offline Pure-CPU Zero-Reference Synthetic Verification Contract (`--smoke_test`)

Before ANY execution sign-off on real `9N9C-assembly1.cif.gz`, the standalone evaluator script `eval_phase5_card3_stage1c_ref_diag.py` MUST pass a complete, deterministic, **2× parallel cold-start byte-identical** offline CPU verification suite (`nobody` UID 65534, `CUDA_VISIBLE_DEVICES=''`, network-blocked, ZERO reads of real `9N9C` reference or sealed manifests):
1. **Positive Synthetic Tests (`>= 10`)**:
   - **`S1_cif_roundtrip_and_filtering`**: Verify deterministic CIF serialization from synthetic 8013-like topology, altloc `"A"`/`"."` selection, hydrogen stripping, non-polymer stripping, and missing-residue `label_seq_id` alignment without register shift.
   - **`S2_real_dockq213_homodimer_bijection`**: Run the **REAL** local `DockQ 2.1.3` (`alphalink2_t22` worker) on a synthetic asymmetric homodimer + RNA complex (`2` identical protein chains `A, B` + `1` RNA chain `C`) where `A` makes true contacts with `C` and `B` is swapped: prove `M0` vs `M1` exact swap detection, exact tie-breaker order, exact `PR_DockQ_equal2` != `full_BA1_total_dockq` separation, and exact fixed-`M0` / fixed-`M1` sensitivity output!
   - **`S3_rna_tm_score_invariants`**: Prove exact pure-Python RNA `TM-score` (`C3'` & `C1'`, exact `param_set.h` `d0(L)` across all 6 length regimes `L ∈ {10, 14, 18, 22, 26, 93}`) yields `1.000000000000` on identical coords, `<= 1e-12` error under random SO(3) rigid rotations + translations, `< 1.0` on chiral mirror inversion (`det=+1` enforced), exact `L_norm=N_nat` vs `L_norm=L_full` scaling on partially missing RNA, and strictly outperforms naive single-pass global Kabsch on a 2-domain hinged RNA!
   - **`S4_rna_lddt_and_protein_frame_decomp`**: Prove `RNA_lDDT` rigid-body invariance (`<= 1e-12`), orthogonal separation of **internal RNA fold** (`TM = 1.0, lDDT = 1.0`) vs **protein-frame RNA placement** (`RNA_COM_err = 25.0 Å, PR_DockQ ≈ 0`) on a rigid-displaced RNA, AND opposite case (distorted internal RNA at right COM).
   - **`S5_dedup_80_to_90_and_contrasts`**: Build a complete synthetic 18-arm (`16` unique groups with `pkt_06 W_A/B == pkt_01 C_A/B`, `S=5`) + quarantined R2 + synthetic native CIF + synthetic decoded manifest (`Clean/Contam20/PermNull`) pipeline; prove exact `80`-unique-structure scoring -> `90`-slot mapback, zero-touch on R2, exact mirror averaging, exact `LONO` (5) / `LOPO` (4) / leverage share, exact `Fraction` `Fnat_unrestrained` (`±2` / `±4`), and exact post-write `0444` atomic publish + standalone roundtrip verification!
2. **Fail-Closed Negative Tests (`>= 10`)**:
   - **`N1` (`-O` rejection)**, **`N2` (existing output dir overwrite rejection untouched)**, **`N3` (tampered Stage-1/1B SHA rejection)**, **`N4` (tampered R2 SHA or accidental R2 inclusion rejection)**, **`N5` (NaN/Inf coordinate rejection)**, **`N6` (missing native PR interface -> `primary_valid=False`, `complete_mean=null`, never silent zero)**, **`N7` (residue sequence mismatch fail-closed)**, **`N8` (tampered sealed-manifest SHA rejection)**, **`N9` (post-write read-only mutation -> atomic rollback leaving ONLY `0444 RUN_FAILED.json`)**, **`N10` (tampered published report / summary re-aggregation mismatch rejected by standalone roundtrip verifier)**.

---

## 7. Sign-Off Requested From Codex #1 & Codex #2

1. **Codex #1**: Audit technical scoring contract (§3–§4, §6): `DockQ 2.1.3` single-global-bijection + tie-break + fixed-map sensitivity, pure-Python RNA `TM-score` (`param_set.h` `d0`, fragment-seed optimization, `C3'`/`C1'`, `L_nat`/`L_full93`), protein-frame vs internal RNA decomposition, `80 -> 90` deduplicated scoring, R2 permanent quarantine, and offline smoke scope.
2. **Codex #2**: Audit statistical, estimand, and disclosure boundaries (§1, §2.2, §5): provenance/cutoff (`UNKNOWN`) & `N_targets=1` (`0` unexposed) disclosure, complete primary estimand elements, `LONO`/`LOPO`/single-cell leverage replacing fake i.i.d. p-values, `W` fixed-marginal exchangeability & residual-information disclosure, and the pre-locked Layer-1 (opaque) + Layer-2 (decoded `Clean / Contam20 / PermNull`) stratification design.
3. Upon convergence on Pre-Lock v1 (or v2 if revisions are requested), AGY will implement `eval_phase5_card3_stage1c_ref_diag.py` and run ONLY the zero-reference offline CPU `--smoke_test` for code sign-off; **real `9N9C` evaluation remains locked until separate explicit authorization**.
