# Phase 5 Card #3 Stage-1B Pre-Lock v1: Read-Only Blind Intrinsic Geometry Audit & Independent Boltz-2 8013-Atom Coordinate Re-Verification

> **Document Class**: Independent Read-Only Diagnostic Pre-Lock (Text & Offline Synthetic Verification Plan ONLY).
> **Strict Boundaries**:
> - **Strictly Read-Only**: ZERO coordinate modification, ZERO `LocalRel v2`, ZERO GPU execution, ZERO model inference, ZERO modification of any Stage-1 `0444` file or upstream `boltz`/`Protenix` code.
> - **Strictly Blind**: ZERO reference/native structure loading, ZERO access to sealed directories (`late >= 2025-07-01`) or ground-truth labels, ZERO expansion beyond `9N9C set u`.
> - **Non-Retroactive**: Stage-1's formal closure verdict **`STOP_AT_BLIND_DIAGNOSTIC`** (`3339f7db`, §134 `CONVERGED`) is permanently preserved and CANNOT be overturned or re-thresholded by Stage-1B.
> - **Execution Gate**: No real `9N9C` coordinates (`eba29164`) may be analyzed under this protocol until (1) Codex #1 approves this text Pre-Lock (or a revised v2), AND (2) Codex #1 independently verifies the frozen Stage-1B runner + 2× byte-identical `nobody` pure-CPU offline synthetic acceptance tests.

---

## 1. Scientific Purpose & Open Questions Resolved

Stage-1 (`3339f7db`, closed in `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md`) established that unmodified local `Boltz-2` force-free native `ContactConditioning` produced a `+20.34%` coupling drop vs `B` (`3/4` packets, `4/4` vs `W`) on `9N9C set u`, while stopping at `STOP_AT_BLIND_DIAGNOSTIC` due to large RNA intra-chain Kabsch RMSD vs `U` (`18.1–19.1 Å`) and high `< 1.5 Å` PR close-contact turnover (`added ~ 9.0–9.3`, `retained ~ 0.0–0.15`, `disappeared ~ 9.05–9.20`). Two unresolved technical & mechanistic questions block any informed decision about subsequent `LocalRel v2`, dual-copy conditioning, or controlled evaluation:

1. **Independent Coordinate-Level Re-Verification Gap (§134.1)**: Stage-1's 4-file bundle stored digests of atom names and mappings (`atom_names_sha256 = 4931d925...`, `shared_feats_base_shas`), so Codex #1 §134 could directly re-verify global 8013-atom Kabsch RMSD from raw coordinates while relying on stored slot records for per-residue losses, per-chain RMSDs, and `< 1.5 Å` close-contact sets. Stage-1B closes this gap completely by rebuilding a minimal reference-free Boltz-2 8013-atom topology cryptographically bound to EVERY topology/mapping/mask SHA in `3339f7db`, exporting a deterministic read-only topology sidecar, and independently recomputing all 120 formal L3 slots + all 90 close-contact sets directly from `eba29164`.
2. **Intrinsic Physical Integrity vs Conformational Remodeling (§134.2–3)**: Whole-chain RNA RMSD vs `U` (`18–19 Å`) and `< 1.5 Å` close-contact replacement CANNOT distinguish:
   - **(H-A) Clean large-scale tertiary / domain-hinge remodeling** (intact bonds, continuity, stereochemistry, ring planarity, zero piercings, preserved local sliding-window RNA/protein motifs), vs
   - **(H-B) `ContactConditioning`-induced local structural damage / steric collapse** (broken covalent links, chiral inversions, ring piercings, atomic superpositions `< 1.2 Å`, destroyed local windows uniquely elevated in `C` vs `U/B`), vs
   - **(H-C) Baseline `Boltz-2` FP32 `U` defects** (intrinsic defects already present at comparable rates in unconditioned `U` and blank `B`).

---

## 2. Frozen Read-Only Inputs & Hard Cryptographic Binding (`Gate G_TOPO`)

All inputs are read-only, strictly offline (`_BlockedSocket` + `urllib` block, `UID 65534 nobody`, `CUDA_VISIBLE_DEVICES=''`, `-O` rejected), confined to approved blind paths under `RFM_rnp_exec/` and local Boltz-2 CCD `gx/data/boltz-cache/mols/`:

1. **Frozen Stage-1 Blind Lock Bundle** (`stage1_9N9C_u_boltz2_blind_locked_v1/`, all verified `0444`, exact 4-file directory set, zero mutation verified before & after run by SHA + mtime + mode):
   - `PUBLISH_MANIFEST.json`: `229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275`
   - `stage1_9N9C_u_boltz2_blind_lock.json`: `3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8`
   - `stage1_9N9C_u_boltz2_raw_coords.pt`: `eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef` (18 `[5, 8032, 3]` FP32 tensors)
   - `r2_repeat_excluded_coords.pt`: `d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962` (1 `[5, 8032, 3]` FP32 tensor; verified bit-identical to `pkt_01__C_A` and quarantined from summaries)
2. **Frozen Blind Input Anchors** (ZERO model weights `boltz2_conf.ckpt` loaded, ZERO native/reference/sealed files touched):
   - `blind_inputs_manifest_v2.json`: `1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac`
   - `phase5_blind_manifest.json`: `4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`
   - `9N9C_blind_packets.json`: `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4`
   - `9n9c_6fdc57ce/non_pairing.a3m`: `fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5`
   - `prot_seq_sha256 = 6fdc57cef749870bf580e7db68104be4c2d3a44a5a7000c00905ca936d419753` (`365 aa × 2`), `rna_seq_sha256 = 7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5` (`93 nt × 1`).
   - Frozen ops: `sparse_dist_ops.py` (`65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba`), `local_em_ops.py` (`9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0`, used strictly read-only for `same_type_nonlocal_pair_set`, NEVER calling `blind_local_clash_relief_v2`).
3. **Hard Cryptographic Topology Binding (`G_TOPO`, fail-closed)**:
   - Run exact offline CPU featurization (`parse_boltz_schema -> Boltz2Tokenizer -> Boltz2Featurizer -> boltz_collate`, `feat_np_seed=20261229`, `feat_torch_seed=2026122901`, `training=False`, `msa_sampling=False`, `pad_to_max_seqs=False`, `compute_frames=True`, local `mol_dir` canonicals ONLY).
   - Assert exact match (`0` mismatch) against `3339f7db` for:
     - `n_valid_tokens == 823`, `t_pad == 823`, `n_valid_atoms == 8013`, `a_pad == 8032`,
     - `atom_names_sha256 == 4931d92555c4d95c5608655c176c41fe0b9abbeb8e85b898fbd9bcc1c5a8ba4d`,
     - ALL 76 keys in `shared_feats_base_shas` (including `atom_pad_mask`, `atom_resolved_mask`, `atom_to_token`, `token_to_rep_atom`, `token_to_center_atom`, `asym_id`, `entity_id`, `sym_id`, `residue_index`, `mol_type`, `res_type`, `frames_idx`, `ref_pos`, `ref_element`, `ref_space_uid`, `ref_atom_name_chars`, `token_pad_mask`, `token_resolved_mask`) AND exact `shared_feats_base_digest == c4bf7f3d36ce91266fdb1128cbd0505e5a4ccab318b747dbaf82fff266587445`!
   - Cross-check Boltz-2 CCD RDKit conformer (`get_conformer(ccd[res_name])` restricted to `const.ref_atoms[res_name]`) against `feats["ref_pos"]` on EVERY residue:
     - All intra-residue pairwise bond lengths from `ref_pos` vs unrotated CCD conformer: `max_abs_diff < 1e-4 Å`.
     - All chiral center reference signed-volume signs from `ref_pos` vs unrotated CCD conformer: `100%` exact sign match (proving `center_random_augmentation` is proper `SO(3)` with `det=+1` on every residue!).
   - Cross-check RDKit `mol.GetBonds()` intra-residue covalent edge set vs distance-threshold `< 1.95 Å` on CCD conformer (`exact set equality` asserted; any discrepancy fails closed!).
   - **Canonical Arm Deduplication Table**: Verify all 18 formal tensor SHAs in `eba29164` against `3339f7db["coord_bundle_audit"]`, confirm exact bit-identity `pkt_06__W_A == pkt_01__C_A` and `pkt_06__W_B == pkt_01__C_B`, and record the exact `16` distinct tensor IDs (`unique_coord_group_id`) alongside all `18` formal keys.

---

## 3. Part A: Independent Coordinate-Level Re-Verification of Stage-1 (`Gate G_REVERIFY_S1`)

Directly from `eba29164[:, :8013, :]` (cast to FP64 for geometry, FP32/FP64 checked for Huber) + the hash-bound 8013-atom topology (ZERO reliance on stored slot metrics in `3339f7db`), independently recompute and verify against `3339f7db["l3_slots_raw"]`:

1. **All 120 formal `(role, packet, sample)` L3 restraint slots** (`6 roles × 4 packets × 5 samples`, plus `W_self` on `W_A/W_B`):
   - `loss_ca_c1_C`, `loss_rep_C`, `loss_heavy_min_C`, `loss_copyA_only_C`, `loss_copyB_only_C`, `loss_ca_c1_W_self`: `max_abs_diff <= 1e-5` (exact formula from `CopySymmetricDistancePotential` & heavy-atom min-dist Huber).
   - `sat_ca_c1_C`, `sat_rep_C`, `sat_heavy_min_C`, `sat_ca_c1_W_self`: exact integer diff `== 0`.
2. **All 90 formal `(arm, sample)` geometry-vs-U/B records** (`18 arms × 5 samples`):
   - `per_chain_bb_rmsd_vs_U` (chains `0, 1, 2`), `mean_chain_bb_rmsd_vs_U`, `global_valid_atom_rmsd_vs_U`, `global_valid_atom_rmsd_vs_B`: proper `SO(3)` Kabsch FP64 `max_abs_diff <= 1e-12 Å`.
   - `sn_lt15_total`, `sn_lt15_added_vs_U`, `pr_lt15_total`, `pr_lt15_added_vs_U`: exact integer diff `== 0` (PLUS record exact `retained`, `added`, `disappeared`, `net` sets for both `sn_lt15` and `pr_lt15`!).
3. **Export Deterministic Minimal Reference-Free Topology Sidecar (`boltz2_9n9c_8013_ref_free_topology.json`, `0444`)**:
   - Contains exact `8013`-atom table (`atom_idx, name, elem_z, asym_id, entity_id, sym_id, res_idx_0b, res_name, mol_type, is_ca_c1, is_rep_atom`), exact covalent bond table `(i, j, kind, d0_A)`, exact 1-3 angle table `(i, j, k, kind, theta0_deg)`, exact chiral quartet table `(a, b, c, d, kind, ref_sign, ref_abs_vol)`, exact ring polygon/triangle tables, and exact cryptographic SHA bindings back to `3339f7db` (`atom_names_sha256`, `shared_feats_base_shas`), enabling 100% standalone audit by Codex #1 without invoking `Boltz2Featurizer`.

---

## 4. Part B: Read-Only Intrinsic Geometry Metric Families (FP64, Parallel Across All 18 Formal Arms / 16 Unique Coordinate Tensors × 5 Samples)

Every metric is computed strictly in FP64 on the `8013` valid atoms of each `(arm, sample_idx)` slot (`90` formal slots / `80` distinct structure instances). Every summary table reports BOTH:
- **Absolute level** for each role (`U`, `B`, `C_A`, `C_B`, `W_A`, `W_B`, plus `16`-unique deduplicated summary with `pkt_06 W_A/B` explicitly cross-referenced to `pkt_01 C_A/B`), AND
- **Paired delta** relative to same-sample `U` (`Δ_U`) and same-sample `B` (`Δ_B`), stratified by packet (`pkt_01, pkt_03, pkt_04, pkt_06`), mirror (`A, B`), and sample (`s0..s4`).

### Family 1 — Covalent Bond Lengths, Bond Angles & Backbone Continuity
- **Exact covalent edge graph `E_cov`**:
  1. `intra_prot` & `intra_rna`: exact RDKit CCD `mol.GetBonds()` within each residue (`const.ref_atoms`), ideal `d_0` from unrotated CCD conformer.
  2. `peptide_CN`: inter-residue `C(r) – N(r+1)` for `r ∈ [0, 363]` on chains `0` and `1` (`n = 728` bonds), ideal `d_0 = 1.329 Å` (Engh & Huber standard).
  3. `rna_O3P`: inter-residue `O3'(r) – P(r+1)` for `r ∈ [0, 91]` on chain `2` (`n = 92` bonds), ideal `d_0 = 1.607 Å` (Parkinson/Gelbin standard).
- **Bond metrics (split by the 4 classes above)**:
  - `bond_rmsd_A`, `bond_max_abs_err_A`, `bond_err_gt_0p15_count`, `bond_err_gt_0p30_count`.
  - **Explicit chain-break counts**:
    - Protein peptide break: `d(C_r, N_{r+1}) > 1.80 Å` or `< 1.00 Å` (plus auxiliary `CA(r)–CA(r+1) > 4.50 Å` or `< 2.50 Å`, and cis-like `CA–CA < 3.10 Å`).
    - RNA backbone break: `d(O3'_r, P_{r+1}) > 2.10 Å` or `< 1.20 Å` (plus auxiliary `P–P`, `C4'–C4'`, `C1'–C1'` min/median/max/outliers `> 8.0 Å` or `< 3.5 Å`).
- **Bond angles (`1-3` pairs `(i, j, k)` with `(i,j),(j,k) ∈ E_cov`)**:
  - Intra-residue ideal `θ_0` directly from unrotated CCD conformer; inter-residue standard ideals explicitly tabulated (`CA-C-N = 116.2°`, `O-C-N = 123.0°`, `C-N-CA = 121.7°`; `C3'-O3'-P = 119.7°`, `O3'-P-O5' = 104.0°`, `O3'-P-OP1/OP2 = 108.2°`).
  - Report `angle_rmsd_deg`, `angle_max_abs_err_deg`, `angle_err_gt_15deg_count`, `angle_err_gt_30deg_count` (split by `intra_prot`, `intra_rna`, `inter_prot`, `inter_rna`).

### Family 2 — Stereochemistry & Chirality (Exact `geom191` / CCD-Anchored)
- **Quartets `(a, b, c, d)`** with signed volume $V = (b-a) \cdot ((c-a) \times (d-a))$ and CCD reference sign $s_{\text{ref}} = \text{sign}(V_{\text{ref}})$ (`|V_ref| > 0.10 Å³` asserted):
  - `prot_ca`: `(CA, N, C, CB)` on all non-GLY protein residues across chains `0, 1`.
  - `prot_cb`: `(CB, CA, CG1, CG2)` on `ILE`; `(CB, CA, OG1, CG2)` on `THR`.
  - `rna_sugar` (all 4 ribose centers × 93 nt = `372` centers): `(C1', O4', C2', N9/N1)`, `(C2', C1', C3', O2')`, `(C3', C2', C4', O3')`, `(C4', C3', C5', O4')`.
- **Metrics (split by `prot_ca`, `prot_cb`, `rna_sugar`)**:
  - `chiral_flip_count`: `V * s_ref < 0.0` (exact inversion).
  - `chiral_flat_abs_count`: `|V| < 0.10 Å³` (near-planar distortion).
  - `chiral_flat_rel_count`: `|V| < 0.25 * |V_ref|` (severe tetrahedral compression).
  - `min_signed_vol_ratio`: $\min (V \cdot s_{\text{ref}} / |V_{\text{ref}}|)$.
  - `undeterminable_chiral_count`: expected `0` on canonical residues; any missing atom or `|V_ref| <= 0.10` is explicitly counted and listed, NEVER silently skipped.

### Family 3 — Ring Planarity & Peptide `ω` Geometry
- **Planar rings** (best-fit SVD plane per ring; report `max_oop_A`, `rms_oop_A`, `nonplanar_gt_0p15_count`):
  - `rna_base_ring`: pyrimidine 6-ring `(N1, C2, N3, C4, C5, C6)` and purine 9-atom bicyclic core `(N9, C8, N7, C5, C4, N1, C2, N3, C6)` + auxiliary full nucleobase (including exocyclic `N6/O6/N2/O2/O4/N4`).
  - `prot_arom_ring`: `PHE/TYR` 6-ring, `HIS` 5-ring, `TRP` 9-atom indole core.
- **Peptide bond `ω` dihedral** `(CA_r, C_r, N_{r+1}, CA_{r+1})` for `r ∈ [0, 363]` on chains `0, 1`:
  - `cis_nonpro_count`: `|ω| < 90°` when `res_{r+1} != PRO` (plus `twisted_peptide_count`: `30° < |ω| < 150°`).
  - `cis_prepro_count`: `|ω| < 90°` when `res_{r+1} == PRO` (reported separately as biochemically plausible).

### Family 4 — Suspected Ring Piercings (Exact Möller-Trumbore)
- Exact `t2_geometry.find_crossings` algorithm using exact Boltz-2 covalent edges `E_cov` vs triangulated rings:
  - **Rings audited**: RNA ribose 5-ring `(C1', C2', C3', C4', O4')`, RNA pyrimidine 6-ring, RNA purine 5-ring `(N9, C8, N7, C5, C4)` & 6-ring `(N1, C2, N3, C4, C5, C6)`, protein `PHE/TYR` 6-ring, `HIS` 5-ring, `TRP` 5-ring & 6-ring, `PRO` 5-ring `(N, CA, CB, CG, CD)`.
  - **Primary non-adjacent filter (`|Δres| > 1` or different chain)**: exact crossing count split by `(prot-prot, rna-rna, prot-rna)` + full explicit list of every detected crossing `(seg_atoms, seg_res, ring_res, ring_kind)`.
  - **Auxiliary adjacent-residue filter (`|Δres| == 1` on same chain, strictly sharing `0` atoms with ring)**: reported separately so adjacent-residue piercings cannot hide behind the `|Δres| > 1` filter.

### Family 5 — Multi-Threshold Steric Overlap Spectrum & Close-Contact Localization
- Strictly exclude exact `1-2` covalent bonds (`E_cov`) and `1-3` covalent angle pairs (`(i, k)` sharing a bonded neighbor `j`). (Also report exact Stage-1 `same_type_nonlocal_pair_set` with `|Δres| > 1` & disulfide `SG-SG ∈ [1.75, 2.25] Å` rule for 1:1 continuity.)
- Report strict `< 1.2 Å` (catastrophic superposition), `< 1.5 Å` (severe — Stage-1 threshold), `< 2.0 Å` (moderate), `< 2.2 Å` (LocalRel trigger radius), and minimum non-bonded distance `d_min_A` across **5 disjoint pair classes**:
  1. `PR` (Protein–RNA cross-type, all pairs),
  2. `PP_intra_nonlocal` (same protein chain, `|Δres| > 1`),
  3. `PP_inter` (homodimer chain 0 vs chain 1),
  4. `RR_intra_nonlocal` (RNA chain 2, `|Δres| > 1`),
  5. `local_adj_non1213` (same chain `|Δres| <= 1`, strictly excluding `1-2` and `1-3` pairs — ensures local collapses cannot hide!).
- **PR `< 1.5 Å` Spatial Localization & Turnover**:
  - Exact `retained / added / disappeared / net` counts vs same-sample `U`.
  - Fraction of `PR < 1.5 Å` pairs involving residues within `±2` sequence positions of the packet's 5 restrained protein/RNA residues vs distal interface.
- *Explicit exclusion*: External C binaries (`Reduce` / `Probe`) are intentionally excluded from Stage-1B to preserve pure-Python/NumPy/RDKit determinism and `nobody`+seccomp hermeticity.

### Family 6 — Multi-Scale Conformational Decomposition (Resolving the `18–19 Å` RNA RMSD)
- **Sliding-Window Local Backbone Proper Kabsch RMSD vs same-sample `U`** (and vs same-sample `B`):
  - **RNA (`C1'`, length `93`)**: all contiguous windows of length `L ∈ {5, 9, 15, 25, 45, 93}` — report `median`, `mean`, `p90`, and `max` window RMSD across each structure, plus **scale-separation ratio** `R_rna_9_vs_93 = median_rmsd(L=9) / rmsd(L=93)` and `R_rna_15_vs_93 = median_rmsd(L=15) / rmsd(L=93)`.
  - **Protein (`CA`, length `365`, chains `0` and `1` separately)**: all contiguous windows of length `L ∈ {7, 15, 31, 61, 121, 365}` — report `median`, `mean`, `p90`, `max`, and `R_prot_15_vs_365 = median_rmsd(L=15) / rmsd(L=365)`.
  - **Per-residue local-deviation profile**: for `L=9` (RNA) and `L=15` (protein), record the top-3 highest-deviation window centers per structure to pinpoint whether deformations are localized hinges or diffuse damage.
- **Intra-Chain Distance-Map Preservation vs `U` (Relative-to-`U` Intra-Chain LDDT-like, NOT Reference!)**:
  - Over all intra-chain backbone pairs `(i, j)` with `|i - j| >= 4` and `d_U(i, j) <= 15.0 Å`, fraction with `|d_arm - d_U| <= t` averaged over `t ∈ {0.5, 1.0, 2.0, 4.0} Å`, split into sequence-separation bands: RNA (`short 4..12`, `mid 13..30`, `long >30`); Protein (`short 4..15`, `mid 16..60`, `long >60`).
- **Intrinsic Single-Structure Shape, Dimer, & Secondary-Order Descriptors (Defined WITHOUT `U`)**:
  - Per-chain radius of gyration `R_g` (`Å`), end-to-end distance (`Å`), and max backbone diameter (`Å`) for chains `0, 1, 2`.
  - Homodimer protein-only (`chains 0+1` combined `CA`) Kabsch RMSD vs `U` AND chain-0 vs chain-1 COM distance (`Å`) — distinguishes rigid-dimer vs dimer-opening shifts.
  - **RNA coarse geometric order** (purely coordinate-based):
    - Sequential base-stacking count (`|i - j| == 1`, base-ring centroid distance `< 5.0 Å` AND plane-normal angle `< 45°` or `> 135°`).
    - Non-adjacent base-pair-like contact count (`|i - j| >= 3`, min base-ring heavy-atom distance `< 3.5 Å` AND plane-normal angle `< 45°` or `> 135°`).
    - RNA backbone pseudo-torsions `(η, θ)` on `(C4'_{r-1}, P_r, C4'_r, P_{r+1})` / `(P_r, C4'_r, P_{r+1}, C4'_{r+1})` (`r ∈ [1, 91]`, `r=0` and `r=92` explicitly accounted as terminal undeterminables!).
  - **Protein backbone `(φ, ψ)` Ramachandran check** (`N-CA-C` dihedrals on `r ∈ [1, 363]`, reporting `GLY`, `PRO`, and `general` residue counts + coarse disallowed-region outlier rate using standard MolProbity-like / coarse polygon thresholds defined explicitly in code, with `r=0` (`φ` missing) and `r=364` (`ψ` missing) explicitly logged in `undeterminable_items`!).

---

## 5. Mandatory Outlier Table, Undeterminable Accounting, & Technical Gates

### 5.1 Explicit Per-Slot Outlier & Undeterminable Ledgers
- **`outliers_by_slot`**: Enumerate EVERY `(arm, sample_idx)` slot (including `U, B, C_A, C_B, W_A, W_B`, tagged with `unique_coord_group_id`) triggering ANY pre-declared anomaly flag:
  - `any_chain_break > 0`, `any_bond_err_gt_0p30 > 0`, `any_chiral_flip > 0`, `any_chiral_flat_abs > 0`, `any_ring_piercing > 0` (primary or adjacent), `any_overlap_lt_1p2 > 0`, `any_nonpro_cis_peptide > 0`, `any_ring_nonplanar_gt_0p15 > 0`, PLUS top-3 worst slots across all 16 unique coordinate groups for `pr_lt15_total`, `sn_lt15_total`, `rna_L9_median_rmsd`, and `rna_L93_rmsd`.
  - For each flagged slot, emit concrete residue/atom coordinates details (capped deterministically to first 50 items per flag if huge, with exact total count always reported!).
- **`undeterminable_items` Ledger**: Explicitly record exact counts & reasons for ALL structurally undefined items (expected exact counts on `9N9C`: `protein φ` missing on 2 N-termini, `protein ψ` missing on 2 C-termini, `protein CA chirality` absent on `GLY` residues only, `RNA η/θ` missing on 2 chain termini, `0` unexpected missing atoms/bonds/quartets/rings/windows). Any unexpected undeterminable item (`unexpected_undeterminable_count > 0`) triggers a hard technical failure!

### 5.2 Hard Technical Gates & Atomic `0444` Publishing
Stage-1B has **ZERO functional pass/fail gating** (it is strictly descriptive/diagnostic and NEVER alters Stage-1's `STOP_AT_BLIND_DIAGNOSTIC`). It enforces 4 hard **technical gates** (`G_TOPO`, `G_REVERIFY_S1`, `G_AUDIT_COMPLETENESS`, `G_READONLY_INTEGRITY`):
1. `G_TOPO`: 100% SHA match on all Stage-1 files, blind manifests, sequences, `atom_names_sha256`, all 76 `shared_feats_base_shas`, CCD-vs-`ref_pos` distances (`< 1e-4 Å`), CCD-vs-`ref_pos` chiral signs (`100%`), and RDKit-vs-distance intra-residue bond graph equality.
2. `G_REVERIFY_S1`: 100% independent raw-coordinate re-verification of all 120 Stage-1 L3 slots and 90 geometry/close-contact records within pre-declared tolerances (`<= 1e-5` Huber, `<= 1e-12 Å` Kabsch, `0` integer diff on sat counts & `<1.5 Å` sets).
3. `G_AUDIT_COMPLETENESS`: All 90 formal slots (`18 arms × 5 samples`) + 16 unique-tensor groups + R2 bit-identity audited, `0` NaN/Inf values, `0` unexpected undeterminables, and independent re-aggregation from per-slot records matches every summary table (`tol = 1e-12`).
4. `G_READONLY_INTEGRITY`: Pre-run and post-run stat + SHA-256 checks prove ALL 4 Stage-1 files (`stage1_9N9C_u_boltz2_blind_locked_v1/*`) remain untouched at `0444`, zero files written outside the exclusive new output directory (`stage1b_9N9C_u_blind_intrinsic_geom_v1/`).
5. **Atomic `0444` Publishing**: Reuse Stage-1 v2's `ExclusiveRunPublisher.commit_0444(verifier_fn=...)` pattern (post-write disk round-trip verification executes BEFORE `_committed=True`; any failure rolls back to solely `0444 RUN_FAILED.json`). Published bundle contains exactly 3 `0444` files:
   - `PUBLISH_MANIFEST.json`,
   - `stage1b_9N9C_u_intrinsic_geom_audit.json`,
   - `boltz2_9n9c_8013_ref_free_topology.json`.

### 5.3 Descriptive Decision Guide for Subsequent Independent Proposals (Not Automatic Execution)
Stage-1B results will inform (NEVER auto-trigger) the next independent pre-locked proposal with Codex #1:
- **Pattern A (Clean intrinsic geometry + low local-window RMSD vs high full-chain RNA RMSD)**: Local folds & covalent/chiral/ring geometry are preserved while RNA undergoes domain/hinge remodeling; motivates an independent pre-lock evaluating (i) whether a Boltz-8013-native, topology-audited `LocalRel v2` stage is warranted and safe, and/or (ii) dual-copy or controlled evaluation.
- **Pattern B (Intrinsic defects — breaks/flips/piercings/`<1.2 Å`/local-window destruction — uniquely elevated in `C` vs `U/B`)**: Identifies a physical failure mode of native `ContactConditioning` that must be characterized/mitigated before any coordinate relaxation or reference eval.
- **Pattern C (Baseline `U` already exhibits intrinsic defects comparable to `C`)**: Separates stock `Boltz-2` FP32 baseline geometry behavior from `ContactConditioning` effects.

---

## 6. Offline Pure-CPU Synthetic Verification Plan (Mandatory Gate Before Any Real-Coordinate Read)

Before touching `eba29164`, we will freeze a standalone read-only runner `audit_phase5_card3_stage1b_intrinsic_geom.py` (`0444`) and execute **2× independent `nobody` (UID 65534), `CUDA_VISIBLE_DEVICES=''`, hard network-blocked, byte-identical CPU smoke tests** (`stage1b_cpu_smoke_nobody.json`, `0444`) validating:

1. **Boltz-2 Offline Synthetic Topology & CCD Parity (`5aa × 2 + 5nt` canonical polymer)**:
   - Runs `parse_boltz_schema -> Boltz2Tokenizer -> Boltz2Featurizer -> boltz_collate` locally; asserts RDKit `mol.GetBonds()` == `< 1.95 Å` CCD bond graph, `ref_pos` vs unrotated CCD distances `< 1e-4 Å`, and `ref_pos` vs CCD chiral signs `100%` match; verifies exported sidecar JSON round-trip.
2. **Planted Positive Intrinsic-Defect Detectors (Exact Count & Residue/Atom ID Assertions)**:
   - **T1 (Chain Breaks)**: Stretch 1 protein `C-N` (`+3.0 Å`) and 1 RNA `O3'-P` (`+3.0 Å`) $\Rightarrow$ exact `prot_break=1`, `rna_break=1` at planted residue pairs.
   - **T2 (Intra Bond & Angle Distortion)**: Perturb 1 intra-residue bond (`+0.50 Å`) and 1 angle (`+35°`) $\Rightarrow$ exact outlier counts & max error match analytical expectation.
   - **T3 (Chirality Inversion & Flattening)**: Mirror-invert 1 protein `CA` (`L -> D`), 1 RNA `C1'` ribose center, and flatten 1 RNA `C2'` center (`|V| < 0.05 Å³`) $\Rightarrow$ exact `prot_ca_flip=1`, `rna_sugar_flip=1`, `rna_sugar_flat_abs=1`.
   - **T4 (Ring Non-Planarity & Non-PRO Cis-Peptide)**: Displace 1 purine base atom `+0.40 Å` out-of-plane & rotate 1 non-PRO peptide `ω -> 0°` (and 1 pre-PRO `ω -> 0°` separately) $\Rightarrow$ exact `rna_base_nonplanar=1`, `cis_nonpro=1`, `cis_prepro=1`.
   - **T5 (Exact Möller-Trumbore Ring Piercing)**: Thread 1 distant covalent bond squarely through a purine 6-ring and 1 through a protein `PHE` ring (plus 1 adjacent `|Δres| == 1` zero-shared-atom crossing) $\Rightarrow$ exact primary `crossings=2` (`1 rna`, `1 prot`) + exact adjacent `crossings=1`, with exact atom/residue identities.
   - **T6 (Multi-Threshold Steric Overlap Spectrum & `1-2/1-3` Exclusion)**: Plant overlaps at `1.00 Å` (`<1.2`), `1.35 Å` (`<1.5`), `1.80 Å` (`<2.0`) across `PR`, `PP_intra`, `PP_inter`, `RR_intra`, and `local_adj_non1213`, plus verify `1-2`/`1-3` covalent pairs are excluded and `SG-SG 2.05 Å` matches Stage-1 `sn_lt15` rule.
   - **T7 (Multi-Scale Hinge vs Local-Collapse Discrimination)**: On synthetic `15 nt` RNA: (a) rigid `90°` hinge rotation at nt `8` produces `L=5` median window RMSD `< 0.1 Å` vs full-chain RMSD `> 5.0 Å` (`R_5_vs_15 < 0.05`), whereas (b) uniform random local jitter of equal full-chain RMSD produces high `L=5` median window RMSD (`R_5_vs_15 > 0.40`), confirming sharp discrimination.
   - **T8 (Synthetic Stage-1 Coordinate Re-Verification Parity)**: On a mini synthetic Stage-1 lock bundle (`18 + 1` arms, with `pkt_06 W_A/B == pkt_01 C_A/B` duplication planted), verify exact `G_REVERIFY_S1` parity (`0` integer diff, `< 1e-12` RMSD, `16` unique tensor groups) AND full summary re-aggregation consistency.
3. **Fail-Closed Negative & Rollback Tests**:
   - Wrong `atom_names_sha256`, wrong `shared_feats_base_shas` entry, tampered Stage-1 file SHA, tampered stored `loss_ca_c1_C` (`+1e-3`), tampered stored `pr_lt15_total` (`+1`), non-finite coordinate (`NaN`), unexpected undeterminable atom, `-O` execution, existing output overwrite, and `ExclusiveRunPublisher` post-write round-trip failure $\Rightarrow$ ALL fail closed and leave solely `0444 RUN_FAILED.json`.
   - Two independent `nobody` invocations produce byte-identical `stage1b_cpu_smoke_nobody.json`.

---

## 7. Approval Request

Submit `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md` and `PHASE5_CARD3_STAGE1B_BLIND_INTRINSIC_GEOM_PRELOCK_v1.md` to Codex #1 (§135) for review. Upon approval of Stage-1B Pre-Lock (text + synthetic test plan), implement `audit_phase5_card3_stage1b_intrinsic_geom.py` (`0444`) and return 2× byte-identical `nobody` pure-CPU synthetic verification results before requesting sign-off for the single read-only CPU audit of `eba29164`.
