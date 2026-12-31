# Phase 5 Card #3 Stage-1B Pre-Lock v2: Read-Only Blind Intrinsic Geometry Audit & Independent Boltz-2 8013-Atom Coordinate Re-Verification

> **Document Class**: Independent Read-Only Diagnostic Pre-Lock **v2** (supersedes `v1` `dfa93f5d...`, preserved unmodified at `0444`; fully incorporates all six mandatory revisions from Codex #1 §136).
> **Strict Boundaries**:
> - **Strictly Read-Only**: ZERO coordinate modification, ZERO `LocalRel v2`, ZERO GPU execution, ZERO model inference, ZERO modification of any Stage-1 `0444` file or upstream `boltz`/`Protenix` code.
> - **Strictly Blind**: ZERO reference/native structure loading, ZERO access to sealed directories (`late >= 2025-07-01`) or ground-truth labels, ZERO expansion beyond `9N9C set u`.
> - **Non-Retroactive**: Stage-1's formal closure verdict **`STOP_AT_BLIND_DIAGNOSTIC`** (`3339f7db`, §134 `CONVERGED`, §136 maintained) is permanently preserved and CANNOT be overturned or re-thresholded by Stage-1B.
> - **Staged Authorization Gate (§136)**: This Pre-Lock v2 authorizes ONLY building the standalone Stage-1B runner and running 2× independent `nobody` pure-CPU offline synthetic acceptance tests. **Reading real `9N9C` inputs/MSA/blind lock/coordinates (`eba29164`) remains STRICTLY UNAUTHORIZED** until Codex #1 independently verifies the frozen runner and dual-process synthetic acceptance report and explicitly signs off real Stage-1B execution.

---

## 1. Scientific Purpose & Open Questions Resolved

Stage-1 (`3339f7db`, closed in `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md` + `ERRATA_v1.1.md`) established that unmodified local `Boltz-2` force-free native `ContactConditioning` produced a `+20.34%` coupling drop vs `B` (`3/4` packets, `+17.54%` & `4/4` vs `W`) on `9N9C set u`, while stopping at `STOP_AT_BLIND_DIAGNOSTIC` due to large RNA intra-chain Kabsch RMSD vs `U` (`18.1–19.1 Å`) and high `< 1.5 Å` PR close-contact turnover (`added ~ 8.95–9.25`, `retained ~ 0.00–0.15`, `disappeared ~ 9.05–9.20`). Stage-1B resolves two strictly read-only questions before any subsequent `LocalRel v2`, dual-copy, or evaluation proposal is considered:

1. **Independent Coordinate-Level Re-Verification (`Part A`, Legacy FP32 Replay)**: Rebuild a minimal, self-contained, reference-free Boltz-2 8013-atom topology cryptographically bound to `3339f7db`, export a deterministic read-only topology sidecar JSON sufficient for independent external reconstruction (not mere SHA copying), and directly recompute all 120 archived L3 slot summaries + 40 `W_self` slots + 90 geometry/close-contact evaluations from `eba29164` under exact Stage-1 FP32 numerical semantics.
2. **Read-Only Intrinsic Physical Geometry & Multi-Scale Conformational Decomposition (`Part B`, Independent FP64 Track)**: Directly evaluate all 18 formal arms (`16` unique arm-level coordinate tensors × 5 samples) in FP64 to characterize absolute intrinsic physical health (covalent bonds/angles/continuity, chirality, ring planarity/peptide `ω`, exact Möller-Trumbore ring piercings, 5-class multi-threshold steric overlap spectrum, multi-scale sliding-window conformational decomposition) alongside paired deltas vs same-sample `U` and `B`, explicit outlier lists, and explicit 3-category undeterminable accounting.

---

## 2. Frozen Read-Only Inputs, Conformer Separation, & Hard Cryptographic Binding (`Gate G_TOPO`)

All execution is offline (`_BlockedSocket` + `urllib` hard block, `UID 65534 nobody`, `CUDA_VISIBLE_DEVICES=''`, `-O` rejected prior to directory creation, isolated `NUMBA_CACHE_DIR=/tmp/boltz2_stage1b_numba_uid{uid}` cleaned up on exit), confined to approved blind paths under `RFM_rnp_exec/` and local Boltz-2 CCD `gx/data/boltz-cache/mols/`.

### 2.1 Frozen Stage-1 & Blind Input Anchors (Real-Mode Only; Unused in Synthetic Smoke)
1. **Stage-1 Blind Lock Bundle** (`stage1_9N9C_u_boltz2_blind_locked_v1/`, exact 4 files at `0444`, stat+SHA verified pre- and post-run):
   - `PUBLISH_MANIFEST.json`: `229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275`
   - `stage1_9N9C_u_boltz2_blind_lock.json`: `3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8`
   - `stage1_9N9C_u_boltz2_raw_coords.pt`: `eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef`
   - `r2_repeat_excluded_coords.pt`: `d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962` (verified tensor-byte-identical to `eba29164["pkt_01__C_A"]`, quarantined from summaries)
2. **Blind Inputs & Frozen Ops** (ZERO `boltz2_conf.ckpt` loaded, ZERO native/reference/sealed access):
   - `blind_inputs_manifest_v2.json`: `1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac`
   - `phase5_blind_manifest.json`: `4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`
   - `9N9C_blind_packets.json`: `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4`
   - `9n9c_6fdc57ce/non_pairing.a3m`: `fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5`
   - `prot_seq_sha256 = 6fdc57cef749870bf580e7db68104be4c2d3a44a5a7000c00905ca936d419753` (`365 aa × 2`), `rna_seq_sha256 = 7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5` (`93 nt × 1`).
   - `sparse_dist_ops.py`: `65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba`
   - `local_em_ops.py`: `9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0` (used strictly read-only for `same_type_nonlocal_pair_set`; `blind_local_clash_relief_v2` NEVER called).

### 2.2 Explicit Local CCD Loading & Conformer Separation (§136.2.1 Revision)
- **Complete Canonical Loading**: Because `boltz.data.mol.load_canonicals(mol_dir)` loads amino acids ONLY and omits RNA nucleotides `A, C, G, U`, load canonicals via `load_canonicals(mol_dir)` PLUS explicit `load_molecules(mol_dir, needed)` for all residue names present in the tokenized structure (fail-closed on any missing `{res_name}.pkl`), recording the exact SHA-256 of every loaded `{res_name}.pkl` file in `ccd_mol_pkl_shas`.
- **Two Strictly Separated Conformer Checks**:
  1. **Actual `feats["ref_pos"]` Conformer Consistency Check (Accounting for 10-Conformer Sampling)**: Because `Boltz2Featurizer` (`featurizerv2.py:1176–1225`) draws a per-residue conformer `conf_id ∈ [0..N_conf-1]` (`N_conf = 10` on canonical residues) from the live NumPy RNG stream and applies random augmentation (`featurizerv2.py:1495` `range(torch.max(ref_space_uid))`, which notably skips the last UID), do NOT compare `feats["ref_pos"]` against only default conformer `0`. Instead, for EVERY residue `t`:
     - Extract its full `m × m` same-atom pairwise distance matrix from `feats["ref_pos"]` (over `const.ref_atoms[res_name]`) and compare against ALL `N_conf` RDKit conformers of `molecules[res_name]`.
     - Assert that **at least one** candidate conformer matches with `max_pairwise_dist_residual < 1e-4 Å` AND `max_bond_diff < 1e-4 Å`.
     - Record ALL equivalent matching candidate conformer IDs (`matching_conf_ids`, never requiring uniqueness or claiming recovery of a unique drawn ID!).
     - For every determinable chiral quartet of residue `t` (noting `GLY` has no `CA` chiral center), verify `feats["ref_pos"]` signed-volume sign matches `100%` of the matched candidate conformer(s) (phrased strictly as *"intra-residue distances and determinable chiral signs match the local CCD conformers"*, never inferring every residue underwent `SO(3)` random rotation).
  2. **Fixed Per-Residue Diagnostic Reference Standards (`d0_A`, `theta0_deg`, `chiral_ref_sign`, `chiral_ref_abs_vol`)**: For ALL arms and ALL slots uniformly, derive ideal intra-residue `d0_A`, `theta0_deg`, and chiral reference signed volumes strictly from the **pre-specified canonical CCD conformer `get_conformer(mol)`** (for local `boltz-cache/mols`, conformer ID `0` of each `{res_name}.pkl`, cryptographically bound via `ccd_mol_pkl_shas`).
- **Induced-Subgraph Covalent Bond Graph Verification**: Verify that RDKit `mol.GetBonds()` restricted to the induced subgraph on `const.ref_atoms[res_name]` equals the strict `< 1.95 Å` pairwise distance graph across ALL conformers (`0..N_conf-1`) of every loaded canonical residue (any discrepancy fails closed!).
- **Hard Stage-1 Feature Hash Binding (`G_TOPO`)**: Assert exact `0`-mismatch equality against `3339f7db` for `n_valid_tokens`, `t_pad`, `n_valid_atoms`, `a_pad`, `atom_names_sha256`, ALL 76 keys of `shared_feats_base_shas`, and `shared_feats_base_digest`, plus confirm `18` formal tensor SHAs in `eba29164`, `pkt_06__W_A == pkt_01__C_A`, `pkt_06__W_B == pkt_01__C_B`, and exact `16` unique arm-level coordinate tensor groups.

---

## 3. Part A: Legacy FP32 Stage-1 Replay & Self-Contained Topology Sidecar (`Gate G_REVERIFY_S1`, §136.2.2)

### 3.1 Exact Legacy FP32 Coordinate Re-Verification
Directly from `eba29164[:, :N_valid_atoms, :]` (ZERO reliance on stored slot summaries in `3339f7db`), replay Stage-1 v2's exact numerical contract:
- **Precision & Semantics Match**:
  - `loss_ca_c1_C`, `sat_ca_c1_C`, `loss_rep_C`, `sat_rep_C`, `loss_copyA_only_C`, `loss_copyB_only_C`, `loss_ca_c1_W_self`, `sat_ca_c1_W_self`: exact **FP32** `coords_valid.float()` into `CopySymmetricDistancePotential.evaluate(...)` (preserving original restraint ordering and Torch FP32 accumulation).
  - `loss_heavy_min_C`, `sat_heavy_min_C`: exact **FP32** NumPy coordinates and `eval_heavy_atom_min_dist_huber` accumulation.
  - `sn_lt15_total`, `sn_lt15_added_vs_U`, `pr_lt15_total`, `pr_lt15_added_vs_U`: exact **FP32** NumPy coordinates into `same_type_nonlocal_pair_set` & `protein_rna_close_pair_set` (exact `cKDTree` candidate semantics and strict `< 1.5`).
  - `per_chain_bb_rmsd_vs_U` (chains `0, 1, 2`), `mean_chain_bb_rmsd_vs_U`, `global_valid_atom_rmsd_vs_U`, `global_valid_atom_rmsd_vs_B`: **FP64** `proper_kabsch_rmsd_np`.
- **Full `90 -> 120 + 40` Coverage**: Map the `90` `(arm, sample)` geometry evaluations back onto ALL `120` archived L3 slot records (`6 roles × 4 packets × 5 samples`, explicitly verifying every repeated `U` and `B` packet copy AND all `40` `W_self` evaluations!).
- **Hard Tolerances**: `max_abs_diff <= 1e-5` (Huber losses, `Å²`), `<= 1e-12 Å` (Kabsch RMSD), **`0` exact integer diff** on all sat counts and all `sn_lt15 / pr_lt15` total & added counts!
- **First-Exported Turnover Sets**: Export exact `retained`, `added`, `disappeared` pair counts and signed `net = added - disappeared` (`int`) for `sn_lt15` and `pr_lt15` (explicitly marked as newly exported from raw coordinates and verified against archived `total` and `added` counts).
- **Explicit FP32-vs-FP64 Boundary Audit**: Parallel to the Legacy FP32 replay, compute `< 1.5 Å` close-contact sets and Huber losses in **FP64**, and explicitly report every boundary-flip pair or slot where FP32 and FP64 `< 1.5` classifications differ!

### 3.2 Self-Contained Reference-Free Topology Sidecar (`boltz2_9n9c_8013_ref_free_topology.json`, `0444`)
Export sufficient raw topology metadata (zero coordinates) for an independent script to rebuild and re-hash mappings without invoking `Boltz2Featurizer` or copying SHAs blindly:
- `dimensions`: `n_valid_tokens`, `t_pad`, `n_valid_atoms`, `a_pad`, `valid_prefix_contiguous=true`, `padding_is_trailing_zeros=true`.
- `hash_serialization_spec`: exact specification of `atom_names_sha256` (`"\n".join(atom_names).encode("ascii")`) and `sha256_tensor` (dtype string + shape tuple + little-endian contiguous C-order raw bytes, matching Stage-1 v2 `sha256_tensor` verbatim).
- `tokens`: ordered list of `N_valid_tokens` records `(token_idx, asym_id, entity_id, sym_id, res_idx_0b, res_name, mol_type, atom_start, atom_num, center_atom_idx, rep_atom_idx, ca_c1_atom_idx, frames_idx_triple)`.
- `atoms`: ordered list of `N_valid_atoms` records `(atom_idx, token_idx, name, elem_z, asym_id, entity_id, sym_id, res_idx_0b, res_name, mol_type, is_ca_c1, is_rep_atom, is_center_atom)`.
- `covalent_bonds`: exact ordered list `(i, j, kind, d0_A)` (`i < j`).
- `covalent_angles_13`: exact ordered list `(end_a, center, end_b, kind, theta0_deg)` with canonical `end_a < end_b`.
- `chiral_quartets`: exact ordered list `(a, b, c, d, kind, asym_id, res_idx_0b, res_name, center_name, ref_sign, ref_abs_vol)`.
- `planar_rings` & `piercing_rings`: exact ordered perimeter vertex lists `polygon_atoms` and exact fan `triangles` `(v0, v1, v2)`, plus `core` vs `full_base` plane-fit atom lists.
- `ccd_mol_pkl_shas` and `stage1_binding_shas` (verified independently from reconstructed tensors inside the sidecar round-trip check!).

---

## 4. Part B: Independent FP64 Intrinsic Physical Geometry Audit (6 Metric Families, §136.2.3–2.5)

All Part B metrics are computed strictly in **FP64** on the `N_valid_atoms` valid atoms of every `(arm, sample_idx)` slot. Every summary reports BOTH absolute levels and paired deltas vs same-sample `U` (`Δ_U`) and same-sample `B` (`Δ_B`), keeping **three independent summary denominators strictly separate**:
1. `formal_90_slots` (`18 arms × 5 samples`),
2. `dedup_16_groups_80_slots` (`16 unique arm-level coordinate tensor groups × 5 samples`, explicitly labeled as 80 sample slots across 16 unique arm tensors — NEVER asserting 80 unique structures),
3. `per_packet_paired_20_slots` (`4 packets × 5 samples` per role `U, B, C_A, C_B, W_A, W_B`).

### Family 1 — Covalent Bonds, 1–3 Bond Angles & Polymer Backbone Continuity (§136.2.3)
- **Exact covalent edge set `E_cov`**:
  - `intra_prot` & `intra_rna`: exact induced RDKit CCD `mol.GetBonds()` on `const.ref_atoms`, ideal `d0_A` from fixed `get_conformer(mol)`.
  - `peptide_CN`: `C(r) – N(r+1)` within chains `0, 1`, ideal `d0_A = 1.329 Å` (Engh & Huber).
  - `rna_O3P`: `O3'(r) – P(r+1)` within chain `2`, ideal `d0_A = 1.607 Å` (Parkinson/Gelbin).
- **Bond metrics (split by all 4 classes)**: `bond_rmsd_A`, `bond_max_abs_err_A`, `bond_err_gt_0p15_count`, `bond_err_gt_0p30_count`; explicit **chain breaks**: protein `C-N > 1.80 Å` or `< 1.00 Å` (plus auxiliary `CA-CA > 4.50 Å`, `< 2.50 Å`, cis-like `< 3.10 Å`), RNA `O3'-P > 2.10 Å` or `< 1.20 Å` (plus auxiliary `P-P`, `C4'-C4'`, `C1'-C1'` distributions & outliers `> 8.0 Å` or `< 3.5 Å`).
- **Complete 1–3 Bond Angles `(end_a, center, end_b)` (`end_a < end_b`, ALL 1–3 paths in `E_cov` covered with ZERO implicit drops!)**:
  - `intra_prot` & `intra_rna`: all intra-residue 1–3 pairs in `E_cov`, ideal `theta0_deg` from fixed `get_conformer(mol)`.
  - `inter_prot` (exact count `3 * n_peptide_bonds + n_nonfirst_PRO`):
    - `CA(r) – C(r) – N(r+1)`: `116.2°`,
    - `O(r) – C(r) – N(r+1)`: `123.0°`,
    - `C(r) – N(r+1) – CA(r+1)`: `121.7°` (if `res_{r+1} != PRO`) / `122.0°` (if `res_{r+1} == PRO`),
    - **`C(r) – N(PRO, r+1) – CD(PRO, r+1)`**: `121.0°` (Engh & Huber standard; explicitly enumerated!).
  - `inter_rna` (exact count `4 * n_rna_links`):
    - `C3'(r) – O3'(r) – P(r+1)`: `119.7°`,
    - `O3'(r) – P(r+1) – O5'(r+1)`: `104.0°`,
    - `O3'(r) – P(r+1) – OP1(r+1)`: `108.2°`,
    - `O3'(r) – P(r+1) – OP2(r+1)`: `108.2°`.
  - Report `angle_rmsd_deg`, `angle_max_abs_err_deg`, `angle_err_gt_15deg_count`, `angle_err_gt_30deg_count`, plus coordinate-degeneracy count (`zero_len_bond_in_angle`) split by all 4 classes.

### Family 2 — Stereochemistry & Chirality (CCD-Anchored, §136.2.3)
- **Quartets `(a, b, c, d)`** with $V = (b-a) \cdot ((c-a) \times (d-a))$ and fixed CCD reference sign $s_{\text{ref}} = \text{sign}(V_{\text{ref}})$ (`|V_ref| > 0.10 Å³` asserted):
  - `prot_ca`: `(CA, N, C, CB)` on all non-GLY protein residues;
  - `prot_cb`: `(CB, CA, CG1, CG2)` on `ILE`, `(CB, CA, OG1, CG2)` on `THR`;
  - `rna_sugar` (4 centers/nt): `(C1', O4', C2', N9/N1)`, `(C2', C1', C3', O2')`, `(C3', C2', C4', O3')`, `(C4', C3', C5', O4')`.
- **Metrics (split by `prot_ca`, `prot_cb`, `rna_sugar`; `flip`, `flat_abs`, `flat_rel` explicitly allowed to overlap)**:
  - `chiral_flip_count`: `V * s_ref < 0.0`,
  - `chiral_flat_abs_count`: `|V| < 0.10 Å³`,
  - `chiral_flat_rel_count`: `|V| < 0.25 * |V_ref|`,
  - `chiral_near_zero_unreliable_sign_count`: `|V| < 1e-4 Å³`,
  - `min_signed_vol_ratio`: $\min (V \cdot s_{\text{ref}} / |V_{\text{ref}}|)$,
  - Per-center raw `(V, V_ref, ratio)` emitted for every flagged center in `outliers_by_slot`.

### Family 3 — Ring Planarity & Peptide `ω` Dihedral (§136.2.3)
- **Ring Planarity (Best-Fit SVD Plane; Primary Outlier Locked Strictly to `max_oop_A > 0.15 Å`, Separate Core vs Full-Base Tables)**:
  - `rna_base_core`: pyrimidine 6-ring `(N1, C2, N3, C4, C5, C6)`, purine 9-atom bicyclic core `(N9, C8, N7, C5, C4, N1, C2, N3, C6)`.
  - `rna_base_full` (separate table!): core + exocyclic heavy atoms (`N6/O6/N2/O2/O4/N4`).
  - `prot_arom_core`: `PHE/TYR` 6-ring, `HIS` 5-ring, `TRP` 9-atom indole core.
  - Report `max_oop_A_worst`, `rms_oop_A_mean`, `nonplanar_max_oop_gt_0p15_count` (never requiring RMS > 0.15 since a single `+0.40 Å` displacement on 9 atoms gives RMS `<= 0.1334 Å`).
- **Peptide `ω` Dihedral** `(CA_r, C_r, N_{r+1}, CA_{r+1})` wrapped to `(-180°, 180°]` via `atan2`:
  - `cis_nonpro_count` (`|ω| < 90°`, `res_{r+1} != PRO`), `cis_prepro_count` (`|ω| < 90°`, `res_{r+1} == PRO`), `twisted_all_count` (`30° < |ω| < 150°`, explicitly noting overlap with `cis` on `30° < |ω| < 90°`), `twisted_noncis_count` (`90° <= |ω| < 150°`), plus collinear/zero-norm degeneracy counter.

### Family 4 — Suspected Ring Piercings (Exact Frozen Polygon & Möller-Trumbore Contract, §136.2.4)
- **Frozen Cyclic Polygon Perimeter Orders & Fan Triangulations** (9 canonical ring types; distinct from unordered SVD sets):
  - `rna_ribose_5`: `["C1'", "C2'", "C3'", "C4'", "O4'"]` (3 fan tris)
  - `rna_pyr_6` (`C, U`): `["N1", "C2", "N3", "C4", "C5", "C6"]` (4 fan tris)
  - `rna_pur_6` (`A, G`): `["N1", "C2", "N3", "C4", "C5", "C6"]` (4 fan tris)
  - `rna_pur_5` (`A, G`): `["N9", "C8", "N7", "C5", "C4"]` (3 fan tris)
  - `prot_phe_tyr_6`: `["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]` (4 fan tris)
  - `prot_his_5`: `["CG", "ND1", "CE1", "NE2", "CD2"]` (3 fan tris)
  - `prot_trp_5`: `["CG", "CD1", "NE1", "CE2", "CD2"]` (3 fan tris)
  - `prot_trp_6`: `["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]` (4 fan tris)
  - `prot_pro_5`: `["N", "CA", "CB", "CG", "CD"]` (3 fan tris)
- **Exact Intersection & Deduplication Rules**:
  - Exclude any covalent edge `(a, b) ∈ E_cov` sharing `>= 1` atom with the ring's `polygon_atoms`.
  - Triangle normal `n = (w - v) × (t - v)`; if `||n|| <= 1e-9` record in `coordinate_degeneracy_undeterminables` and skip triangle.
  - Coplanar tolerance: skip if `|n · (end - start)| <= 1e-9`.
  - Parameter interior bound: require strict `t ∈ (1e-7, 1.0 - 1e-7)`.
  - Inclusive triangle interior check: require `n · ((k - h) × (pt - h)) >= -1e-12 * ||n||²` for all 3 oriented edges `(v,w), (w,t), (t,v)` (preventing 0-count misses along internal fan diagonals!).
  - **Canonical deduplication**: deduplicate strictly by `(min(a, b), max(a, b), ring_id)` so piercing an internal fan diagonal counts as **exact `1`** crossing!
- **Exact Edge-vs-Ring Sequence Separation Classification**:
  - If neither endpoint lies on `ring_asym`: `cross_chain` (`primary`, subdivided into `prot-rna`, `prot-prot_inter`).
  - Otherwise let `min_sep = min(|res(e) - ring_res| for e in (a, b) if asym(e) == ring_asym)`:
    - `min_sep > 1` -> `same_chain_nonadj` (`primary`, subdivided into `prot-prot_intra`, `rna-rna_intra`),
    - `min_sep == 1` -> `same_chain_adj_zero_shared` (`auxiliary`),
    - `min_sep == 0` -> `same_residue_zero_shared` (`auxiliary`).
  - Emit exact `(seg_atoms, seg_res_desc, ring_id, ring_res_desc, ring_kind, sep_class, t_hit)` for EVERY detected crossing.

### Family 5 — Multi-Threshold Steric Overlap Spectrum & `PR ±2` Localization (FP64, §136.2.4)
- **Strict Separation from Stage-1 Continuity**: Stage-1's `sn_lt15 / pr_lt15` continuity track is reported separately (both Legacy FP32 and FP64 comparison). Family 5 reports the exact **non-`1-2`/non-`1-3` covalent-excluded FP64 spectrum** across **5 disjoint pair classes**:
  1. `PR` (Protein–RNA cross-type),
  2. `PP_intra_nonlocal` (same protein chain, `|Δres| > 1`),
  3. `PP_inter` (homodimer chain 0 vs chain 1),
  4. `RR_intra_nonlocal` (RNA chain 2, `|Δres| > 1`),
  5. `local_adj_non1213` (same chain `|Δres| <= 1`, strictly excluding `1-2` and `1-3` pairs in `E_cov`).
- **Thresholds & Disulfide Handling**:
  - Report strict `< 1.2 Å`, `< 1.5 Å`, `< 2.0 Å`, `< 2.2 Å` counts.
  - For `PP_intra_nonlocal` and `PP_inter`, report BOTH **raw unexempted** counts AND **disulfide-exempt** counts (exempting ONLY `CYS SG – CYS SG` pairs with `1.75 <= d <= 2.25 Å`, NEVER `< 1.5 Å`), plus exact count of exempted disulfide pairs!
  - **True `d_min_A`**: Compute exact minimum Euclidean distance across ALL valid pairs in each class (NEVER defaulted to `2.2` when no `< 2.2 Å` hit exists; emit `null, defined=false, reason="empty_pair_class"` ONLY if the class contains `0` valid atom pairs!).
- **PR `< 1.5 Å` Spatial Localization (`±2` residues, Evaluated Per `(packet, role, sample)` Without Cross-Packet Label Reuse)**:
  - For EVERY `(packet p, role r, sample s)` evaluated against packet `p`'s original `C(p)` restraints (and additionally against `W(p)` for `W_A`/`W_B` arms; `U` and `B` evaluated per packet `p`, NEVER reusing labels between `pkt_06 W_A/B` and `pkt_01 C_A/B`!):
    - `both_ends_same_restraint_pm2_any_copy`: protein atom within `±2` of `p_k` AND RNA atom within `±2` of `r_k` for the SAME restraint `k` (either protein copy),
    - `both_ends_same_restraint_pm2_assigned_copy`: same restricted to arm's assigned protein copy (`copy 0` for `*_A`, `copy 1` for `*_B`; `null, defined=false, reason="unassigned_role"` for `U`/`B`),
    - `either_end_any_restraint_pm2`: protein atom within `±2` of any `p_k` OR RNA atom within `±2` of any `r_k`,
    - `distal_outside_pm2`: `pr_lt15_total - either_end_any_restraint_pm2`,
    - Fractions over `pr_lt15_total` emit `null, defined=false, reason="zero_pr_lt15"` when `pr_lt15_total == 0`!

### Family 6 — Multi-Scale Conformational Decomposition & Intrinsic Order (FP64, §136.2.5)
- **A. Reference-to-`U` and Reference-to-`B` Comparisons** (same sample index `s`):
  - **Sliding-Window Backbone Proper `SO(3)` Kabsch RMSD**:
    - RNA (`C1'`): `L ∈ {5, 9, 15, 25, 45, L_rna}`; Protein (`CA`, chains `0` and `1` separately): `L ∈ {7, 15, 31, 61, 121, L_prot}`.
    - Any window with `L > chain_len` emits `null, defined=false, reason="window_exceeds_chain_len"`.
    - Summary stats per valid `L`: `median`, `mean`, `p90` (`np.percentile(..., 90, method="linear")`), `max`, plus deterministic top-3 highest-RMSD window start indices (tie-break: lowest start index first).
    - **Scale-separation ratios** (e.g., `R_rna_9_vs_full`, `R_rna_15_vs_full`, `R_prot_15_vs_full`): emit `null, defined=false, reason="full_chain_rmsd_le_1e-6"` whenever denominator `full_chain_rmsd <= 1e-6 Å` (covering `U/U`, `B/B`, and pure rigid-body transforms!), excluded from summary means with explicit `n_defined` denominator.
  - **Homodimer Combined-Protein (`chains 0+1` `CA`) Proper Kabsch RMSD** vs `U` and vs `B` (placed strictly here under `U/B` comparisons, NOT under single-structure descriptors!).
  - **Intra-Chain Distance-Map Preservation vs `U` (Relative-to-`U` Intra-Chain LDDT-like, NOT Native Reference)**:
    - Over intra-chain backbone pairs (`|i - j| >= 4`, `d_U(i, j) <= 15.0 Å`), average fraction preserved within `{0.5, 1.0, 2.0, 4.0} Å`, split by sequence separation bands: RNA (`short 4..12`, `mid 13..30`, `long >30`); Protein (`short 4..15`, `mid 16..60`, `long >60`). Any empty band (`n_ref_pairs == 0`) emits `null, defined=false, reason="empty_distance_band"`.
- **B. Intrinsic Single-Structure Descriptors (Defined WITHOUT `U` or `B`)**:
  - **Compactness & Dimer Spacing**: per-chain unweighted all-valid-heavy-atom `Rg_heavy_A` and `COM_heavy` (plus parallel backbone `Rg_bb_A`, `COM_bb`), end-to-end backbone distance, max backbone diameter, and homodimer chain-0 vs chain-1 COM distance (`heavy` and `bb`).
  - **RNA Coarse Geometric Order**:
    - Base plane normal `n_r` from SVD of base core ring atoms (if degenerate `sigma_2 < 1e-9` -> increment `coordinate_degeneracy_undeterminables`).
    - Sequential base-stacking count (`|i - j| == 1`): `(base_centroid_dist < 5.0 Å) AND (|n_i · n_j| >= cos(45°))` (bidirectional normal condition!).
    - Non-adjacent base-pair-like contact count (`|i - j| >= 3`): `(min_base_core_heavy_dist < 3.5 Å) AND (|n_i · n_j| >= cos(45°))`.
    - RNA backbone pseudo-torsions wrapped to `(-180°, 180°]`:
      - `η(r) = dihedral(C4'_{r-1}, P_r, C4'_r, P_{r+1})` for `r ∈ [1, L_rna - 2]` (`91` items on `93 nt`; `r=0, L_rna-1` are structural boundary exclusions),
      - `θ(r) = dihedral(P_r, C4'_r, P_{r+1}, C4'_{r+1})` for `r ∈ [0, L_rna - 2]` (`92` items on `93 nt`; `r=L_rna-1` is structural boundary exclusion),
      - Paired `(η, θ)` reported over `r ∈ [1, L_rna - 2]` (`91` items), explicitly logging `θ(0)` as actively excluded from the paired view!
  - **Protein Backbone `(φ, ψ)` & `custom_coarse_rama_proxy`**:
    - `φ(r) = dihedral(C_{r-1}, N_r, CA_r, C_r)` for `r ∈ [1, L_prot - 1]` (`r=0` boundary excluded); `ψ(r) = dihedral(N_r, CA_r, C_r, N_{r+1})` for `r ∈ [0, L_prot - 2]` (`r=L_prot-1` boundary excluded); paired `(φ, ψ)` on `r ∈ [1, L_prot - 2]` (`phi_{L_prot-1}` & `psi_0` explicitly logged as excluded from paired view), wrapped to `(-180°, 180°]`.
    - Coarse disallowed-region proxy explicitly labeled **`custom_coarse_rama_proxy`** (explicit periodic rectangle union in `(-180, 180]` per class `general`, `GLY`, `PRO` documented in code & JSON metadata; NOT claimed to be MolProbity KDE!).

---

## 5. Three-Category Undeterminable Accounting, Complete Outlier Ledger, & Technical Gates (§136.2.5–2.6)

### 5.1 Three-Category Undeterminable Ledger (Zero Silent Drops)
1. `structural_boundary_undeterminables`: Exact expected chain-terminal & residue-type exclusions (`prot phi` N-term, `prot psi` C-term, `prot CA chiral` on `GLY`, `prot CB chiral` on non-`ILE/THR`, `rna eta` 5'/3' ends, `rna theta` 3' end, plus explicit active-exclusion counts `theta_0`, `phi_Cterm`, `psi_Nterm` in paired views).
2. `coordinate_degeneracy_undeterminables`: Zero-length vectors, collinear angle/dihedral triples, or degenerate ring planes/triangles (`||n|| <= 1e-9`) caused by predicted coordinates themselves — NEVER hidden and NEVER conflated with parse failures; flagged directly in `outliers_by_slot`!
3. `unexpected_topology_parse_undeterminables`: Missing expected atoms, unmapped residues, invalid `|V_ref| <= 0.10` — MUST equal **`0`**, otherwise `G_AUDIT_COMPLETENESS` fails closed!

### 5.2 Complete `outliers_by_slot` Ledger
Every `(arm, sample_idx)` slot (tagged with `unique_coord_group_id`) triggering ANY anomaly flag is listed with exact **trigger threshold, measured value, residue/atom IDs, and exact total count** (detail list deterministically capped at 50 per flag with exact total count always preserved):
- `chain_break`, `bond_err_gt_0p15`, `bond_err_gt_0p30`, `angle_err_gt_15deg`, `angle_err_gt_30deg`, `chiral_flip`, `chiral_flat_abs`, `chiral_flat_rel`, `chiral_near_zero_sign`, `ring_core_nonplanar_gt_0p15`, `ring_full_nonplanar_gt_0p15`, `cis_nonpro`, `twisted_peptide`, `ring_piercing_primary`, `ring_piercing_aux_adj_or_same_res`, `overlap_lt_1p2`, `overlap_lt_1p5_non1213`, `coordinate_degeneracy`, PLUS deterministic top-3 worst slots across the 16 unique arm tensor groups for `pr_lt15_total`, `sn_lt15_total`, `rna_L9_median_rmsd`, and `rna_full_rmsd`.

### 5.3 Hard Technical Gates & Atomic `0444` Publishing
Stage-1B carries **ZERO functional gating** (strictly descriptive/diagnostic) and enforces 4 hard **technical gates**:
1. `G_TOPO`: Stage-1 bundle SHAs, blind manifests/sequences, `ccd_mol_pkl_shas`, RDKit-vs-`<1.95 Å` bond graph on all 24 × 10 conformers, per-residue `ref_pos` vs 10-conformer distance (`< 1e-4 Å`) & determinable chiral sign consistency (`100%`), `atom_names_sha256`, all 76 `shared_feats_base_shas`, `shared_feats_base_digest`, and `16`-unique-group deduplication.
2. `G_REVERIFY_S1`: Full Legacy FP32 raw-coordinate re-verification of all 120 L3 slots + 40 `W_self` slots + 90 geometry/close-contact evaluations within `1e-5` / `1e-12` / `0` integer diff, plus explicit FP32-vs-FP64 boundary comparison.
3. `G_AUDIT_COMPLETENESS`: All 90 formal slots + 16 unique groups + R2 tensor byte-identity audited, `0` NaN/Inf, `0` `unexpected_topology_parse_undeterminables`, and standalone re-aggregation from per-slot records matches every summary table (`tol = 1e-12`).
4. `G_READONLY_INTEGRITY`: Pre- and post-run stat + SHA-256 verification proving all 4 Stage-1 files remain untouched at `0444`.
5. **Pre-Claim vs Post-Claim Hygiene**:
   - `-O` mode rejection and existing-`out_dir` overwrite rejection execute **BEFORE** claiming/creating any directory (leaving existing files/directory completely untouched with ZERO writes!).
   - Once a fresh `out_dir` is claimed by `ExclusiveRunPublisher`, `commit_0444(verifier_fn=...)` runs complete post-write disk round-trip verification (including **standalone topology sidecar rebuild + hash check against `3339f7db`**, exact 3-file `0444` set check, and full summary re-aggregation) **BEFORE** setting `_committed = True`; any failure rolls back cleanly to solely `0444 RUN_FAILED.json`. Published bundle: `PUBLISH_MANIFEST.json`, `stage1b_9N9C_u_intrinsic_geom_audit.json`, `boltz2_9n9c_8013_ref_free_topology.json`.

### 5.4 Descriptive Decision Guide for Subsequent Independent Proposals (Not Automatic Execution)
- **Pattern A**: Low/clean intrinsic physical defects + preserved local sliding-window RMSD (`L=9/15` RNA, `L=15/31` protein) despite large full-chain RNA RMSD $\Rightarrow$ supports domain/hinge remodeling; informs a separate pre-lock evaluating Boltz-8013-native `LocalRel v2` safety/appropriateness and/or dual-copy/evaluation next steps.
- **Pattern B**: Intrinsic defects (breaks, chiral flips, piercings, `<1.2 Å`, local-window destruction) clearly elevated in `C` **relative to BOTH `U/B` AND `W`** $\Rightarrow$ `C`-specific physical failure mode requiring characterization before relaxation.
- **Pattern C**: Intrinsic defects comparable across `U`, `B`, `C`, `W` (or elevated equally in `C` and `W`) $\Rightarrow$ separates stock `Boltz-2` FP32 baseline behavior or generic non-specific conditioning perturbation from `C`-specific effects (never attributing an equally `W`-elevated defect to `C` specificity!).
- **Pattern D (Mixed / Inconclusive)**: Heterogeneous per-packet/per-sample mix (e.g., clean on some slots, defective on specific outliers) $\Rightarrow$ explicitly reported without forced categorization.

---

## 6. Offline Pure-CPU Synthetic Verification Plan (T0–T8 + Negative/Rollback Suite, §136.2.6)

Standalone frozen runner `audit_phase5_card3_stage1b_intrinsic_geom.py` (`0444`) MUST pass **2× independent `nobody` (UID 65534), `CUDA_VISIBLE_DEVICES=''`, hard network-blocked, byte-identical CPU smoke tests** (`stage1b_cpu_smoke_nobody.json`, `0444`) BEFORE any real Stage-1B sign-off is requested:

- **T0 (Full Canonical 20 aa × 2 + 15 nt RNA Boltz-2 Featurization, Conformer Separation & Sidecar Rebuild)**:
  - Covers ALL 20 standard amino acids (including `GLY`, `PRO`, `ILE`, `THR`, `PHE`, `TYR`, `TRP`, `HIS`, `CYS`) + ALL 4 RNA nucleotides (`A, C, G, U`) across a `20 aa × 2 + 15 nt` synthetic RNP (`55` tokens, `A_pad` padded to multiple of 32), covering ALL `9` ring types, PRO inter-residue `C-N-CD` angle (`3*38 + n_nonfirst_PRO`), RNA `4*14` inter-residue angles, and long windows `L ∈ {5, 9, 15}`!
  - Verifies `load_canonicals + load_molecules` loading, RDKit vs `< 1.95 Å` graph equality across all 24 × 10 = 240 CCD conformers, per-residue `ref_pos` vs 10-conformer distance (`< 1e-4 Å`) & determinable chiral sign consistency (`100%`, recording multi-candidate matches without demanding uniqueness), AND standalone sidecar rebuild reproducing `atom_names_sha256`, `atom_to_token`, `token_to_rep_atom`, `token_to_center_atom`, `frames_idx`, `asym_id`, `entity_id`, `sym_id`, `residue_index`, `mol_type`, `atom_pad_mask` exact SHAs!
- **T1 (Isolated Chain-Break Fixture)**: Rigidly translate suffix segment `r >= 5` on protein chain 0 by `(+3.0, 0, 0) Å` (breaking ONLY peptide bond `C(4)-N(5)`) and RNA `r >= 5` by `(+3.0, 0, 0) Å` (breaking ONLY `O3'(4)-P(5)`) $\Rightarrow$ exact `prot_break=1`, `rna_break=1`, ZERO collateral intra-residue bond/chiral corruption.
- **T2 (Isolated Intra-Residue Bond & Angle Fixture)**: On dedicated single-residue fixtures, stretch 1 terminal sidechain/exocyclic bond by `+0.50 Å` (`exact bond_err_gt_0p30=1`, `0` collateral breaks) and bend 1 terminal bond angle by `+35°` keeping bond length fixed (`exact angle_err_gt_30deg=1`, `0` bond errors). Also verify `C(r)-N(PRO)-CD(PRO)` angle distortion is explicitly detected!
- **T3 (Isolated Chirality Inversion, Absolute/Relative Flattening & Near-Zero Sign)**: Mirror-invert 1 protein `CA`, 1 RNA `C1'`, compress 1 RNA `C2'` into near-planar `|V| < 0.05 Å³` (`flat_abs=1, flat_rel=1`), and compress 1 `C3'` to `|V| < 1e-5 Å³` (`near_zero_unreliable_sign=1`) $\Rightarrow$ exact counts and raw volumes verified.
- **T4 (Isolated Ring Non-Planarity & `ω` Cis/Twisted)**: Elevate 1 atom of a 9-atom purine core by `+0.40 Å` (verifying `max_oop > 0.15` triggers `rna_base_core_nonplanar=1` even though `rms_oop <= 0.1334 Å`!), rotate 1 rigid suffix at a non-PRO peptide to `ω = 0°` (`cis_nonpro=1`), 1 at a pre-PRO peptide to `ω = 0°` (`cis_prepro=1`), and 1 to `ω = 60°` (verifying `cis` & `twisted` overlap explicitly!).
- **T5 (Exact Möller-Trumbore Ring Piercing — Including Regular-Hexagon Center Diagonal!)**:
  - Thread a distant covalent bond squarely through the **exact geometric center** of a regular 6-atom purine/PHE hexagon (intersecting an internal fan diagonal) $\Rightarrow$ **exact `1` crossing** (neither `0` nor `2`!).
  - Also plant 1 RNA ribose 5-ring piercing (`primary`), 1 `prot-rna` piercing (`primary`), 1 adjacent `|Δres| == 1` zero-shared-atom crossing (`auxiliary`), and 1 coplanar / outside-triangle near-miss (`0` crossings).
- **T6 (Multi-Threshold Steric Overlap Spectrum, `SG-SG` Disulfide, True `d_min`, & FP32-vs-FP64 Boundary Flip)**:
  - Plant overlaps at `1.00 Å` (`<1.2`), `1.35 Å` (`<1.5`), `1.80 Å` (`<2.0`) across all 5 disjoint classes (`PR`, `PP_intra_nonlocal`, `PP_inter`, `RR_intra_nonlocal`, `local_adj_non1213`), verify `1-2`/`1-3` excluded.
  - Explicitly test `CYS SG – CYS SG` at **`2.05 Å`** (exempt in disulfide-exempt `<2.2`, NOT exempt for non-SG at `2.05 Å`) AND `CYS SG – CYS SG` at **`1.40 Å`** (NEVER exempt in `<1.5` or `<2.2`!).
  - Verify true `d_min_A > 2.2 Å` when all pairs exceed `2.2 Å` (never capped at `2.2`), and verify Codex #1's exact boundary vector `(1.2000000476837158, 0.8999999165534973, 0.0)` demonstrates FP32 (`1.5`, NOT `<1.5`) vs FP64 (`1.499999988`, `<1.5`) boundary-flip reporting!
- **T7 (Deterministic Multi-Scale Hinge vs Equal-RMSD Jitter + Self/Rigid-Body Nullability)**:
  - Fixed `15 nt` C1' line (`x_k = [4.0*k, 0, 0]`, `k=0..14`), rigid `90°` z-rotation of `k >= 8` around `k=7`: assert full-chain RMSD `≈ 7.966 Å > 5.0 Å`, `L=5` median window RMSD `< 1e-12 Å`, `R_5_vs_15 < 0.05`.
  - Fixed-seed (`20261229`) isotropic jitter rescaled by binary search to match hinge full-chain proper Kabsch RMSD within `<= 1e-6 Å`: assert `R_5_vs_15 > 0.40`.
  - Self-comparison (`U/U`) and exact global rigid-body transform (`R @ x + t`, `det(R)=+1`): assert full-chain RMSD `<= 1e-12 Å` and scale-separation ratio emits `null, defined=false, reason="full_chain_rmsd_le_1e-6"`.
- **T8 (Decoupled Synthetic `18 + 1` Stage-1 Bundle End-to-End Parity & Complete Fail-Closed/Rollback Suite)**:
  - Build a mini synthetic Stage-1 `0444` bundle (`20 aa × 2 + 15 nt`, `18 + 1` arms with `pkt_06__W_A/B == pkt_01__C_A/B` planted, `S=5`) using exact Stage-1 FP32 slot computation; run full Stage-1B pipeline -> assert `G_TOPO=PASS`, `G_REVERIFY_S1=PASS` (`120` slots + `40` `W_self` + `90` geom exact match), `G_AUDIT_COMPLETENESS=PASS`, `G_READONLY_INTEGRITY=PASS`, `16` unique arm groups, `PR ±2` distinct labels on `pkt_06 W` vs `pkt_01 C`, and standalone sidecar round-trip PASS.
  - **Negative / Semantic Tamper / Rollback Suite** (updating outer synthetic manifest SHA on semantic tampers so the target gate itself is provably exercised!):
    - Wrong `atom_names_sha256` (`G_TOPO` fail), wrong `shared_feats_base_shas` entry (`G_TOPO` fail), tampered Stage-1 `.pt` SHA (`G_TOPO` fail), tampered stored `loss_ca_c1_C` (`+1e-3`, `G_REVERIFY_S1` fail), tampered stored `pr_lt15_total` (`+1`, `G_REVERIFY_S1` fail), tampered `W_self` (`G_REVERIFY_S1` fail), non-finite `NaN` coord (`G_AUDIT_COMPLETENESS` fail), coordinate-degeneracy triangle (`||n||=0`, cleanly logged in `coordinate_degeneracy_undeterminables` & `outliers_by_slot` without crashing), unexpected missing atom (`G_AUDIT_COMPLETENESS` fail), `-O` mode rejection (zero writes), existing-directory overwrite rejection (zero writes, existing file untouched), and `ExclusiveRunPublisher` post-write sidecar/summary round-trip failure (rolls back cleanly to solely `0444 RUN_FAILED.json`).
  - Two independent `nobody` invocations produce byte-identical `stage1b_cpu_smoke_nobody.json`.
