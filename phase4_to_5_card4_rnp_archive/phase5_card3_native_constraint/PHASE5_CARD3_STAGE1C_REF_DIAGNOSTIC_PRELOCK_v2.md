# Phase 5 Card #3 Stage-1C Pre-Lock v2: Controlled Single-Shot Reference Diagnostic Evaluation of Frozen `Boltz-2 ContactConditioning` Coordinates (`9N9C set u`)

> **Revision Lineage, Visibility Scope & Authorization Gate (STRICT PRE-LOCK ONLY — ZERO REFERENCE ACCESS AUTHORIZED YET)**:
> - Preserves `PHASE5_CARD3_STAGE1C_REF_DIAGNOSTIC_PRELOCK_v1.md` (`6adb7d1d0ff0afb0b43ba1853d19d410e447f73c72817914e0f3025182c10d40`, `0444`) strictly unmodified and incorporates **100% of Codex #1 §144** and **Codex #2 §88** revisions (summarized in §0.1 below).
> - **Stage-1B Archive & Typo Note (Without Touching Frozen `a77159bd`)**: `PHASE5_CARD3_STAGE1B_CLOSURE_REPORT_v1.md` (`a77159bd`, `0444`) is archived (`CONVERGED`, per Codex #1 §144). Two minor display-rounding/order notes are logged transparently here: L73 `dedup_80` `rna L15 vs U = 5.1446 -> 5.14` (not `5.15`), L74 merged `C` `rna L15 vs B = 5.48244 -> 5.482` (not `5.483`), and L91 `outliers_by_slot` first `50` items follow bond-class and topology traversal order. Stage-1's formal verdict **`STOP_AT_BLIND_DIAGNOSTIC`** (`3339f7db`, closure chain `3fc70c08 + 0df269db + d496d9a3`) remains permanently unmodified.
> - **Role- & Time-Scoped Visibility Statement (per Codex #2 §88.1)**:
>   - At this Pre-Lock v2 freeze (`2026-12-29T13:02Z`), **the reference-comparison outputs of this frozen `Boltz-2` batch (`eba29164`) against `9N9C-assembly1.cif.gz` are NOT yet visible to any participant**.
>   - This does **NOT** claim project-wide historical label ignorance: `9N9C` was previously evaluated under Card #2B (`Protenix-v2`), Codex #2 previously audited historical Card #2B disclosure tables containing opaque IDs, and AGY/Codex #1 inspected Stage-1/1B blind surrogates (including `pkt_01` loss reduction and `W(pkt_06) == C(pkt_01)`) before proposing Stage-1C. Read-only permissions and SHA-256 locks verify artifact immutability, NOT absence of historical exposure.
>   - **Timestamps**: Stage-1 blind freeze `2026-12-29T11:18Z`; Stage-1B blind freeze `2026-12-29T12:38Z`; Stage-1C Pre-Lock v1 freeze `2026-12-29T12:54Z`; Stage-1C Pre-Lock v2 freeze `2026-12-29T13:02Z` — all strictly **prior to** any `Boltz-2` vs `9N9C` reference visibility.
> - **Authorization Boundary**: Freezing Pre-Lock v2 authorizes **ONLY** protocol sign-off by Codex #1 & Codex #2; after dual sign-off on Pre-Lock v2, AGY will implement the standalone scripts and run ONLY the **§6 zero-reference offline pure-CPU synthetic verification suite (`nobody` UID 65534, `CUDA_VISIBLE_DEVICES=''`, network-blocked)**. **NO reading of `9N9C-assembly1.cif.gz`, `stage1_sealed_manifest.json` (`4cd5ed2c`), or any `late >= 2025-07-01` directory is authorized until separate explicit execution sign-off.**
> - **Evidentiary & Cutoff Boundaries**:
>   - `9N9C` is **1 previously exposed dev target** (`N_exposed = 1`, max independent units `<= 1`, **`0` unexposed independent validation targets**). Multiple packets (`4`), mirrors (`2`), and samples (`5`) do **NOT** expand independent target sample size (`N_targets = 1`).
>   - Local `boltz2_conf.ckpt` (`090e82ac...`, `epoch=37, global_step=23750`): **`training_cutoff = UNKNOWN`**, **`template_cutoff = UNKNOWN`**, **`training_inclusion = UNVERIFIED`** (public release/availability date != verified training inclusion).
>   - **Forbidden Claims**: NO prospective generalization claim, NO training-cutoff attribution, NO cross-model superiority claim (`Boltz-2` vs `Protenix-v2`), NO assumption that `Boltz-2` `U` has `DockQ == 0`, NO equating "no observed advantage over `W`" with equivalence or zero specificity. All `late >= 2025-07-01` paths and non-`9N9C` targets (`8ZQ9`, `8CBO`) remain strictly closed.

### 0.1 Explicit Diff Ledger (`v1 6adb7d1d -> v2`)
1. **Packet Grid & Projection Architecture (§2.1, §5.2 — Codex #1 §144.1 & Codex #2 §88.2)**: Replaced v1's "4-of-6 random draw / Contam20 mixing" wording with the verified public frozen Card #2B contract (`eval_phase5_card2b_stage1b_diag.py` `37aec337` L91–104, 407–409, 1053–1086; `2bc4a130` L174) specifying `{pkt_01, pkt_03, pkt_04, pkt_06}` as the exact `2×2` grid `{P1, P2} × {Clean, PermNull}` (`Contam20` structurally unselected); decoupled Layer-1 scoring from a separately-authorized one-shot `9N9C`-only projection (`9n9c_layer2_projection.json`) carrying trusted `9N9C cif_sha256` and zero `8ZQ9/8CBO`/per-pair-distance bytes; separated Card #2B **`common_pm2/pm4`** (union of `Clean+Contam20+PermNull` endpoints) from Layer-1 **`own_pm2/pm4`** (packet's own `C(p)` endpoints).
2. **`DockQ 2.1.3` Exact Residue Alignment, Cache Isolation & Coverage (§3.2–§3.3, §4.1 — Codex #1 §144.2)**: Locked `DockQ.py` (`7b9d112c`) & `parsers.py` (`878921b9`) SHAs; enforced single-char reversible chain aliases + `auth_seq_id = label_seq_id` + preserved gaps + `no_align=True` + explicit `get_aligned_residues` check; cleared all `@lru_cache`s / unique paths (`A->B->A` regression); separated `CA`/`C1'`/`C3'` intersections without dropping heavy-atom residues; explicitly defined `aligned_interface_coverage` & `n_common_bb_atoms`; distinguished `DockQ` FP32 `< 5.0 Å` vs standalone FP64 `<= 5.0 Å`; prohibited fallback to remaining map when a PR interface is missing; defined `PP`-missing handling for `S_MAP_1`.
3. **RNA `TM-score` MM Weighting, `lDDT`, Windows & Frame Decomposition (§4.2 — Codex #1 §144.3)**: Fixed MM tangent Kabsch weight to exact **`(1 + s_k/d0^2)^(-2)`** (replacing buggy `-1` exponent); anchored local `USalign/param_set.h` (`L32–48`, SHA `7fc7a399...`); specified independent optimization per `L_norm` (`N_nat` vs `93`); defined exact `lDDT` (`i < j`, strict `< 15.0` and `< {0.5,1,2,4}`, per-residue mean), contiguous `label_seq_id` windows, chirality det `±1` plane caveat, and exact Pythagorean frame decomposition `RMSD_frame^2 = ||ΔCOM||^2 + RMSD_frame_centered^2` (removing "orthogonal" phrasing).
4. **Statistical Estimands, Cross-Packet Cancellation, `LOCO` & Exhaustive Decision Tree (§1.1, §5.1–§5.2 — Codex #2 §88 & Codex #1 §144.4)**: Added role/time visibility & separate `template_cutoff = UNKNOWN`; disclosed exact cross-packet algebraic cancellation when `W(pkt_06) == C(pkt_01)`; added joint effective intersection for `(C-B, C-W)`, observed-subset equal-weight formula, win/tie/loss + missing counts + `1e-12` tie rule, **`LOCO` (leave-one-cell-out)** fixing Codex #2's 2×2 counterexample, `zero_net_sum -> null` leverage rule, within-draw `C(Clean) - C(PermNull)` (`10` cells), `stratum × draw` counts table, and a mutually exclusive, collectively exhaustive priority-ordered decision tree (`D0 -> D1 -> D4 -> D2 -> D3 -> D5`).

---

## 1. Scientific Question & Mutually Exclusive Exploratory Decision Tree

**Bounded Mechanistic Direction Question (Single Exposed Target `9N9C set u`, Frozen `eba29164`, Zero GPU / Zero Re-Inference)**:
> Relative to matched-noise unconditioned (`U`), background-only (`B`), and fixed-marginal mismatch (`W`) controls — and within the pre-existing `P1/P2 × {Clean, PermNull}` structure — did force-free native `Boltz-2 ContactConditioning` (`d_upper = 18.0 Å, force = False`) shift `9N9C`'s protein–RNA interface (`PR_DockQ_equal2`) **toward** or **away from** native, and how did the observed RNA conformational drift affect native internal RNA fold (`RNA_TM_C3p_Lnat`, `RNA_lDDT_C1p`)?

### 1.1 Priority-Ordered, Mutually Exclusive & Collectively Exhaustive Decision Tree (Internal Prioritization ONLY — Never Confirmatory!)
Evaluated strictly on the **joint effective intersection** of `(C - B, C - W)` (using pre-rounding tolerance `1e-12`; `> 0` means strictly `> +1e-12`, `<= 0` means `<= +1e-12`). All buckets are strictly exploratory internal project-routing labels on `N_targets = 1`:

1. **`D0_UNDETERMINED_OR_INCOMPLETE`** *(highest priority)*: Triggered if Layer-2 projection is absent/unverified, OR the decoded `Clean` stratum is missing/empty (`< 2` expected packets or `< 10` complete cells), OR ANY primary cell in overall 4-packet (`20` cells) or `Clean` (`10` cells) is missing (`primary_valid == False`) in the joint `(C - B, C - W)` intersection. *Action*: Do NOT make Clean-dependent routing decisions.
2. **`D1_DIRECTIONAL_POSITIVE_CANDIDATE_FOR_MULTITARGET`**: Not `D0`, AND **ALL** of the following hold simultaneously:
   - Overall 4-packet (`20` cells): `PR_DockQ_equal2(C - B) > 0` AND `C - W > 0`, AND `LONO (5/5) > 0`, `LOPO (4/4) > 0`, **`LOCO (20/20) > 0`** on BOTH `C - B` and `C - W`;
   - `Clean` stratum (`2` packets, `10` cells): `PR_DockQ_equal2(C - B) > 0` AND `C - W > 0`, AND `Clean LONO (5/5) > 0`, `Clean LOPO (2/2) > 0`, **`Clean LOCO (10/10) > 0`** on BOTH `C - B` and `C - W`, AND within-draw `C(Clean) - C(PermNull) > 0` (`10` cells);
   - Internal RNA fold non-degradation gate holds on **BOTH** overall 4-packet AND `Clean` stratum: `Δ_RNA_TM_C3p_Lnat(C - B) >= -0.05` AND `Δ_RNA_lDDT_C1p(C - B) >= -0.05`.
   - *Action*: Justifies pre-locking blind multi-target + RNA-MSA verification (Option B) before post-relaxation.
3. **`D4_DIRECTIONAL_NEGATIVE_OR_NULL`**: Not `D0/D1`, AND `PR_DockQ_equal2(C - B) <= 0` on **BOTH** overall 4-packet AND `Clean` stratum. *Action*: Retain negative/null directional conclusion; do NOT expand unmodified recipe or substitute clash relaxation for missing interface direction.
4. **`D2_NO_OBSERVED_ADVANTAGE_OVER_MISMATCH_W`**: Not `D0/D1/D4`, AND `Clean` `PR_DockQ_equal2(C - B) > 0`, while `Clean` `PR_DockQ_equal2(C - W) <= 0` (explicitly reported as "no observed advantage over fixed-marginal mismatch `W`" — NEVER "proven zero specificity" or "equivalence"!). *Action*: Retain generic-perturbation / unestablished-advantage diagnosis; do NOT substitute `LocalRel v2`.
5. **`D3_FRAGILE_OR_RNA_DEGRADED`**: Not `D0/D1/D4/D2`, AND `Clean` `C - B > 0` AND `Clean` `C - W > 0`, BUT fails at least one stability criterion (overall `C - B`/`C - W` sign, overall or `Clean` `LONO`/`LOPO`/`LOCO`, or `C(Clean) - C(PermNull)`) OR fails the internal RNA gate (`< -0.05` on overall or `Clean`). *Action*: Document mixed/fragile or RNA-degraded result; prioritize diagnosing RNA fold stabilization rather than claiming rescue.
6. **`D5_MIXED_OR_UNDETERMINED`** *(exhaustive catch-all)*: Any remaining sign combination (e.g., overall `C - B > 0` while `Clean` `C - B <= 0`). *Action*: Retain mixed/undetermined diagnosis.

---

## 2. Provenance, Frozen Bindings, Restricted `9N9C` Projection & Quarantine Rules

### 2.1 Frozen Upstream Inputs (Verified by SHA-256 Before Reading Any Reference)
- **Stage-1 Frozen Bundle** (`stage1_9N9C_u_boltz2_blind_locked_v1/`, `0444`):
  - `PUBLISH_MANIFEST.json`: `229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275`
  - `stage1_9N9C_u_boltz2_blind_lock.json`: `3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8`
  - `stage1_9N9C_u_boltz2_raw_coords.pt`: `eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef` (`18` formal arms × `[5, 8032, 3]` FP32; `16` unique tensor SHA groups)
  - `r2_repeat_excluded_coords.pt`: `d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962` — **PERMANENTLY QUARANTINED** (raw byte SHA-256 & `stat` verification ONLY; **STRICTLY FORBIDDEN to call `torch.load` or deserialize R2 in any path!**).
- **Stage-1B Frozen Bundle** (`stage1b_9N9C_u_blind_intrinsic_geom_v1/`, `0444`):
  - `PUBLISH_MANIFEST.json`: `8c26c94796b67e787be0f18684125379ff3575874e60caa27842854293293364`
  - `boltz2_9n9c_8013_ref_free_topology.json`: `6070a994f13f8305dcaa7e4b385bd27a7616930d779e09e0a3a6895df39235b2` (`8,013` valid heavy atoms, `823` tokens)
  - `stage1b_9N9C_u_intrinsic_geom_audit.json`: `a294b623348dafcd4c8c8a4aa62c282417a23b83f72afeb4194299ddb5a67799`
- **Public Anchors & Local Software Bindings**:
  - `9N9C_blind_packets.json`: `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4`
  - `stage1_public_packet_summary.json`: `28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3`
  - `blind_inputs_manifest_v2.json`: `1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac` (`entity 0`: protein `365 aa × 2`, `6fdc57ce...`; `entity 1`: RNA `93 nt × 1`, `7cfa2e16...`)
  - Local `DockQ 2.1.3` (`alphalink2_t22` Python): `DockQ/DockQ.py` (`7b9d112c9abd18711de43f1f56145301944460dc59b8bc52853b464cf6d7a887`), `DockQ/parsers.py` (`878921b9b4d6f2e92cd39920dd1abc83142511c06956afb4c5e4c22dcb1f76e0`).
  - Local `USalign/param_set.h` (`L32–48` `parameter_set4final_C3prime` formula reference only; binary unused): `7fc7a3996086af1a58852548a52660eec7fdabb75ba83b6e0577d0f61d029e27`.

### 2.2 Strict Decoupled Architecture: Projection -> Layer-1 (Sealed) -> Layer-2 (per §144.1)
Because hashing/parsing the mixed multi-target `eval_sealed_2b/stage1_sealed_manifest.json` (`4cd5ed2c...`) physically reads `8ZQ9/8CBO` bytes, Stage-1C NEVER lets the main evaluator open `4cd5ed2c` directly. Instead, upon future explicit authorization, execution separates cleanly into three stages:
1. **Optional Separately-Authorized One-Shot Projection (`project_9n9c_layer2_manifest.py`, run ONLY under explicit authorization)**:
   - Verifies `4cd5ed2c` SHA-256 once, checks exact `9N9C` `blind_packets_sha256 == 260d0a8d...`, and writes an immutable `0444` **`9n9c_layer2_projection.json`** containing strictly:
     - `source_sealed_manifest_sha256` (`4cd5ed2c`), `blind_packets_sha256` (`260d0a8d`), `cif_sha256` (pre-existing trusted SHA of `9N9C-assembly1.cif.gz` from `build_stage1_packets.py:573-588`),
     - Exact 4-ID bijection `{pkt_01, pkt_03, pkt_04, pkt_06} -> (packet_id ∈ {P1, P2}, arm_name ∈ {Clean, PermNull})` (failing closed if any of the 4 cells is missing/duplicated or if `Contam20` appears!),
     - `PermNull` `accidental_sat_le_18A_count` for `P1` and `P2` (cross-checked against public summary `28df4390`: `0` and `1`),
     - `P1` and `P2` `common_mask_endpoints_by_entity` and `iface_denoms_precheck` (`common_pm2/pm4`, cross-checked against `28df4390`).
   - **Strictly Excluded From Projection**: ZERO `8ZQ9`/`8CBO` fields, ZERO per-restraint native distances, ZERO `Drop1`/`Contam20`/`RNA_BP` row tables. (If future authorization approves ONLY 4 labels without `common_mask`, the projection restricts strictly to approved fields and marks Card #2B `common_pm2/pm4` unavailable.)
2. **Stage-1C Layer-1 (Label-Independent Reference Scoring — Sealed BEFORE Layer-2)**:
   - Consumes ONLY frozen Stage-1/1B bundles + `9N9C-assembly1.cif.gz` (verified against trusted `cif_sha256` from projection when provided; if run without projection, explicitly records `cif_sha_provenance = "runtime_recorded_only"` and NEVER calls it a priori bound!).
   - Scores all `16` unique tensor groups × `5` sample slots = `80` deduplicated tensor-group slots ONCE (explicitly labeled **deduplicated tensor-group sample slots**, NOT "80 proven distinct structures"), caches coordinate-level scores by `(unique_coord_group_id, sample_idx, coord_sha256)`, maps back to all `90` formal slots, computes packet-dependent `own_pm2/pm4` & native restraint distances AFTER mapping back to `90` slots (NEVER reusing `pkt_01` context for `pkt_06`!), and seals `stage1c_layer1_opaque_report.json` + SHA-256 BEFORE Layer-2 runs!
3. **Stage-1C Layer-2 (Stratified Association)**:
   - Consumes the sealed Layer-1 report + `9n9c_layer2_projection.json`, binds both SHAs, computes decoded `Clean`/`PermNull` stratified contrasts, within-draw `C(Clean) - C(PermNull)` (`10` cells), and Card #2B `common_pm2/pm4` exact-rational `Fnat_unrestrained`, then writes `stage1c_layer2_stratified_report.json` + `PUBLISH_MANIFEST.json` (`0444`). If Layer-2 projection is absent, decision bucket is locked to **`D0_UNDETERMINED_OR_INCOMPLETE`**.
- **Read-Only Non-Mutation & Rollback Barrier**: Before first read AND inside the post-write verifier (strictly BEFORE `_committed = True`), assert identical `stat/size/SHA-256` of all 4 Stage-1 files, all 3 Stage-1B files, and `9N9C-assembly1.cif.gz` (plus projection if used); any failure triggers atomic rollback leaving ONLY `0444 RUN_FAILED.json`. Reject `python -O`, reject existing output dir overwrite, and enforce runtime network hard-block.

### 2.3 Cumulative Attempt & Exposure Ledger (per Codex #2 §83/§85/§88.1)
- Prior `9N9C` attempts: Card #2B Stage-1 (`f7ebe4d6`/`0d80ced6` FAIL), Stage-1b (`53320ce1`/`85be3acd`), Stage-1c (`18692c4f`/`708b9793`, `86d492e1`+`84f0bdab`) on `Protenix-v2`; Card #2C Stage-0/1a/1b on frozen `Protenix-v2`; Card #3 Stage-0 (`6603e6f3`), Stage-1 (`3339f7db` `STOP_AT_BLIND_DIAGNOSTIC`), Stage-1B (`a294b623` `CONVERGED` Pattern C / Mixed) on `Boltz-2`.
- **Stage-1C** is Exploratory Reference Comparison Attempt #1 **strictly for this frozen `Boltz-2` batch (`eba29164`)** (NOT project-wide first touch of `9N9C`).

---

## 3. A Priori Coordinate, Atom, Residue & Homomer Chain-Mapping Contract

### 3.1 Predicted Structure Serialization (`eba29164` + `6070a994`)
- Slice valid prefix `coords[s, :8013, :]` (cast to FP64; assert finite; exclude trailing `8013..8031`).
- Deterministic mmCIF serialization (`%.6f` coordinate precision, verified by immediate read-back key/atom-count/coord check `<= 1e-5 Å`):
  - Single-char chain IDs: `asym_id 0 -> "A"`, `asym_id 1 -> "B"` (`365 aa`), `asym_id 2 -> "C"` (`93 nt`);
  - **`auth_seq_id = label_seq_id = res_idx_0b + 1`** (`1..365` / `1..93`), empty insertion code `" "`, heavy atoms only (`elem_z > 1`), `altloc = "."`, `occ = 1.0`, `b_iso = 20.0`, `entity_type = Polymer`.

### 3.2 Native BA1 Structure Cleaning, Polymer Inventory & Separate Atom Intersections (`§144.2`)
1. **Full Polymer Inventory First**: Parse `_entity_poly` (`entity_id`, `pdbx_seq_one_letter_code_can`) and `_pdbx_poly_seq_scheme` (when present; else `1..len(seq)` per entity) BEFORE filtering `_atom_site` records! Verify exact sequence match to `blind_inputs_manifest_v2.json` (`entity 0`: `365 aa × 2`; `entity 1`: `93 nt × 1`).
2. **Model, `ATOM`/`HETATM` & Modified-Residue Policy**:
   - Model `"1"` only; strip hydrogens (`type_symbol ∈ {"H", "D"}`).
   - Exclude non-polymer entities (water, ions, small molecules).
   - Within matched polymer entities: accept canonical polymer `group_PDB == "ATOM"` records; if any polymer residue appears with `group_PDB == "HETATM"` (e.g., modified residue/nucleotide with valid numeric `label_seq_id`), **explicitly log** `(label_asym_id, label_seq_id, comp_id, present_heavy_atoms)` in `native_structure_audit.modified_polymer_residues`, and exclude it from canonical `ATOM`-only CIF/scoring unless its standard residue name is canonical (NEVER silently drop or shift `label_seq_id`!).
3. **Altloc Priority & Duplicate-Atom Policy**:
   - Deterministic priority per `(label_asym_id, label_seq_id, label_atom_id)`: prefer `label_alt_id ∈ {".", "?"}` first; if only labeled altlocs exist, prefer `"A"`, else lexicographically smallest altloc if `"A"` is absent; on duplicate identical `(asym, seq, atom, altloc)`, keep first encountered in file order and increment `n_altloc_dropped` / `n_duplicate_atom_conflicts` in `native_structure_audit`.
4. **Separate Valid Residue Intersections (No Cross-Atom Collateral Drops!)**:
   - Residue correspondence is strictly `native label_seq_id == pred (res_idx_0b + 1)` (canonical 1-letter identity asserted for every matched canonical residue; fail closed on any mismatch!).
   - Build **SEPARATE** valid matched-residue sets: `I_prot_CA` (both native & pred have `CA`), `I_rna_C3p` (both have `C3'`), `I_rna_C1p` (both have `C1'`), and **full heavy-atom per-residue map** (every polymer residue with `>= 1` resolved heavy atom is retained for heavy-atom contacts — NEVER dropping a residue from heavy-atom contacts merely because `CA`, `C1'`, or `C3'` is missing!).
5. **Reversible Single-Char Chain Aliases & Gap-Preserving Clean Native CIF for `DockQ 2.1.3`**:
   - Sort native entity `0` chains lexicographically by `label_asym_id` as `(N_p1, N_p2)` and entity `1` as `N_r`; assign reversible single-character aliases (`"X"`, `"Y"`, `"Z"` — or exact single-char `label_asym_id` when all 3 are distinct single ASCII letters, storing full reversible map `alias <-> orig_label_asym_id <-> orig_auth_asym_id`!).
   - Write cleaned native BA1 mmCIF with **`auth_seq_id = label_seq_id`** (`1..L_entity`), empty insertion code `" "`, **preserving all internal numbering gaps** (NEVER renumbering missing residues contiguously!). Verify read-back atom counts, residue numbering, and coordinate fidelity (`<= 1e-5 Å`).

### 3.3 Single Global Within-Entity Homomer Bijection & `DockQ 2.1.3` Precision Contract (`§144.2`)
Because entity `0` has 2 identical protein copies `(N_p1, N_p2)` and entity `1` has 1 RNA chain `N_r`, the **EXACT TWO** entity-determined global bijections are fixed a priori (NEVER allowing `group_chains` sequence clustering to rewrite `M0/M1`!):
- **`M0` (Identity)**: `{alias(N_p1) -> "A", alias(N_p2) -> "B", alias(N_r) -> "C"}`
- **`M1` (Swapped)**: `{alias(N_p1) -> "B", alias(N_p2) -> "A", alias(N_r) -> "C"}`

**Strict Execution Rules**:
1. **Explicit Dual-Map Evaluation + Zero Cache Leakage**: For each of the `80` deduplicated tensor-group sample slots, evaluate **BOTH `M0` and `M1`** (`160` calls) via `DockQ 2.1.3` (`DockQ.py` `7b9d112c`) calling `run_on_all_native_interfaces(pred_model, native_model, chain_map=cm, no_align=True, capri_peptide=False)` with fixed native->pred chain order.
   - After `no_align=True`, explicitly invoke `get_aligned_residues` on each aligned chain pair and **assert 100% exact residue-number (`res.id[1]`) and residue-name match** (failing closed on any shift!).
   - Prevent ALL `@lru_cache` reuse (`DockQ.py` L110/133/437/497/513/548): assign unique per-slot CIF paths AND clear every `DockQ` `@lru_cache` (or execute per-slot fresh worker context) between evaluations (verified via `A -> B -> A` regression in `--smoke_test`!).
2. **Primary Global Bijection Selection (`PRIMARY_MAP_RULE = PR_EQUAL2_GLOBAL_BIJECTION`)**:
   - Require **BOTH** native PR interfaces `(N_p1:N_r, N_p2:N_r)` to be complete and finite on **BOTH** `M0` and `M1`! If EITHER PR interface is missing/NaN on EITHER map, mark `primary_valid = False` and **NEVER silently fall back to the remaining map or remaining interface**!
   - Compute $Q_{\mathrm{PR}}(cm) = \tfrac{1}{2}\big(\mathrm{DockQ}(N_{p1}:N_r; cm) + \mathrm{DockQ}(N_{p2}:N_r; cm)\big)$ for `cm ∈ {M0, M1}` and choose ONE single global `cm*` by exact deterministic tie-break (`tol = 1e-12`):
     1. Higher $Q_{\mathrm{PR}}(cm)$ (margin `> 1e-12`);
     2. Higher `full_BA1_total_DockQ(cm)` (all native interfaces incl. `N_p1:N_p2`, if PP present; margin `> 1e-12`);
     3. Higher mean PR `fnat(cm)` (margin `> 1e-12`);
     4. Lower mean PR `iRMSD(cm)` (margin `> 1e-12`);
     5. Lexicographically `M0`.
   - Under primary tables, **ALL** interfaces (`N_p1:N_r`, `N_p2:N_r`, `N_p1:N_p2`), copy-dependent protein monomer/dimer metrics, protein-frame RNA metrics, and `Fnat_unrestrained` MUST share this **ONE single `cm*`**.
3. **Mandatory Mapping Sensitivities**:
   - **`S_MAP_1` (`full_BA1_total_DockQ` global selection)**: If native `N_p1:N_p2` PP interface is absent/missing, mark `S_MAP_1` unavailable (`defined=False, reason="missing_pp_interface"`). When present, use deterministic tie-break (`tol=1e-12`: `full_BA1_total_DockQ` -> `Q_PR` -> `mean_PR_fnat` -> `min_mean_PR_iRMSD` -> `M0`, explicitly distinguished from `DockQ 2.1.3` stock L944 strict `>` keeping first map), and report exact disagreement count out of `80` slots + full summary table.
   - **`S_MAP_2` (Fixed `M0`)** and **`S_MAP_3` (Fixed `M1`)**: Full contrast tables without per-slot copy swapping, plus per-arm (`U, B, C_A, C_B, W_A, W_B`) `M0/M1` selection frequencies!

---

## 4. Pre-Locked Metrics: Interface Docking, Internal RNA/Protein Folding & Frame Placement

### 4.1 Primary Endpoint Family — Protein–RNA Interface Docking (`DockQ 2.1.3` + Exact-Rational `Fnat_unrestrained`)
- **Primary Endpoint**: `PR_DockQ_equal2` (equal-weight mean of `N_p1:N_r` and `N_p2:N_r` under `cm*`; `N_p1:N_p2` PP interface reported separately and excluded from `PR_DockQ_equal2`).
- **Per-Interface Fields**: `DockQ`, `fnat`, `fnonnat`, `iRMSD`, `LRMSD`, `F1`, `clashes` (explicitly `< 2.0 Å` residue-pair clashes per `DockQ 2.1.3`), `nat_total` (native `< 5.0 Å` contacts in FP32 per `parsers.py:221`/`operations.pyx:53-62`), **`aligned_interface_coverage`** (explicitly defined as `(# native < 10.0 Å interface residues present in aligned intersection) / (# total native < 10.0 Å interface residues)`), **`n_common_bb_atoms`** (interface backbone atoms used in `iRMSD`), plus 3-term DockQ decomposition (`fnat/3`, `irmsd_term/3`, `lrmsd_term/3`).
- **Standalone FP64 `<= 5.0 Å` Native Contact Recall & Masked `Fnat_unrestrained` (Exact `fractions.Fraction`)**:
  - Explicitly distinguished from `DockQ 2.1.3`'s FP32 strict `< 5.0 Å` (NEVER demanding boundary identity between FP32 `< 5.0` and FP64 `<= 5.0`!).
  - **Layer-1 (`own_pm2` / `own_pm4`, strictly named `own` — NEVER `common`)**: excludes contacts with either end within `±2` / `±4` of packet `p`'s own `C(p)` endpoints (identical mask applied to `U, B, C, W` for packet `p`).
  - **Layer-2 (`common_pm2` / `common_pm4`, exact Card #2B definition)**: uses `P1/P2` `common_mask_endpoints_by_entity` from `9n9c_layer2_projection.json` (union of `Clean + Contam20 + PermNull` endpoints per entity; excluding if either end is within `±k` of any masked endpoint in that entity; cross-checked per interface against `28df4390`: `P1 A:C=72/27, B:C=20/3`; `P2 A:C=115/73, B:C=10/6`).
  - Exact `Fraction` arithmetic carried through contact ratios, per-packet means, and hierarchical contrasts; **native denominator `kept == 0`** (`fnat` undefined) and **predicted denominator `TP + FP == 0`** (`precision` undefined) tracked separately!

### 4.2 Secondary Endpoint Family — Internal RNA Folding, Protein Folding & Protein-Frame RNA Placement (`§144.3`)
1. **Sequence-Aligned Fixed-Correspondence Internal RNA `TM-score` (Deterministic Multi-Start MM Search — NOT Claimed Globally Optimal or Identical to `USalign`)**:
   - Fixed residue-to-residue correspondence over matched intersection `I_RNA` (`N_aln` residues); exact `USalign/param_set.h` (`L32–48`, SHA `7fc7a399...`) `d0(L_norm)` formula:
     $$d_0(L) = \begin{cases} 0.3 & L \le 11 \\ 0.4 & 11 < L \le 15 \\ 0.5 & 15 < L \le 19 \\ 0.6 & 19 < L \le 23 \\ 0.7 & 23 < L < 30 \\ 0.6\sqrt{L - 0.5} - 2.5 & L \ge 30 \end{cases}$$
   - Objective maximized over proper `R ∈ SO(3)` (`det=+1`), `t ∈ R^3`:
     $$\mathrm{TM}(R, t;\, L_{\mathrm{norm}}) = \frac{1}{L_{\mathrm{norm}}} \sum_{k \in I_{\mathrm{RNA}}} \frac{1}{1 + s_k / d_0(L_{\mathrm{norm}})^2}, \qquad s_k = \|R x_k + t - y_k\|_2^2$$
   - **Exact Frozen Deterministic Optimizer (Fixing v1's `-1` Exponent Bug!)**:
     - Fragment starts: deduplicated lengths in `{N_aln, N_aln//2, N_aln//4, N_aln//8, 12, 8, 4}` clamped to `[4, N_aln]` (contiguous over ordered `I_RNA`, step `1`, recording `label_seq_id` gap span); skip rank-deficient/collinear fragments (`sv[1] <= 1e-9`).
     - From each fragment initial proper Kabsch superposition (`det=+1`):
       1. *Thresholded candidate step* (`d_cut = d0_search = clamp(d0, 4.5, 8.0)`, expanding `+0.5 Å` up to `20` times if `< 3` pairs within `d_cut`): fit proper Kabsch on inliers; **accept ONLY if full-intersection `TM` strictly improves (`> 1e-15`)** (thresholded fit is strictly a candidate generator!).
       2. *Exact MM Tangent-Weighted Kabsch Refinement* (up to `50` iterations, stop when `ΔTM <= 1e-12`): set weights **`w_k = (1.0 + s_k / d0^2)^(-2)`** (exact negative derivative of `(1 + u)^(-1)`, guaranteeing monotonic non-decreasing full-intersection `TM`!), solve weighted proper Kabsch (`det=+1`), and assert monotonic non-decrease (`TM_new >= TM_old - 1e-14`, accepting updates only if strictly improving `> 1e-15`).
     - Tie-breaking across starts: retain earlier start when `|TM_cand - TM_best| <= 1e-12`.
   - **Three Independently Optimized Definitions (Each Computes Own `d0(L_norm)` & Runs Full Optimizer — NEVER Rescaled by `N_nat / 93`!)**:
     - **Primary `RNA_TM_C3p_Lnat`**: atom `C3'`, `I_RNA_C3p`, `L_norm = N_nat_C3p`;
     - **Sensitivity 1 `RNA_TM_C3p_Lfull93`**: atom `C3'`, `I_RNA_C3p`, `L_norm = 93`;
     - **Sensitivity 2 `RNA_TM_C1p_Lnat`**: atom `C1'`, `I_RNA_C1p`, `L_norm = N_nat_C1p`.
2. **Superposition-Free Internal RNA `lDDT`**:
   - Pairs `i < j` (all distinct pairs in `I_RNA`, no sequence-separation exclusion beyond `i != j`), reference inclusion strict `1e-6 < d_ref < 15.0 Å`, 4 thresholds strict `|d_pred - d_ref| < {0.5, 1.0, 2.0, 4.0} Å`, **per-residue equal average** over residues with `>= 1` included neighbor (plus pair-weighted auxiliary value logged; empty denominator -> `null + defined=False`).
   - **Primary `RNA_lDDT_C1p`** (`I_RNA_C1p`) + **Sensitivity `RNA_lDDT_C3p`** (`I_RNA_C3p`).
3. **Internal RNA Kabsch RMSD, Contiguous-`label_seq_id` Sliding Windows & Chirality Mirror Diagnostic**:
   - Full-intersection proper (`det=+1`) Kabsch RMSD on `C3'` and `C1'`.
   - Sliding windows `L ∈ {5, 9, 15, 25}` strictly over **contiguous `label_seq_id` ranges `[start, start + L - 1]`** (NEVER compressing missing gaps!). A window is valid iff all `L` `label_seq_id` positions exist in `I_RNA`; paired deltas vs `B`/`U` compare **identical window `start` positions**!
   - Chirality mirror diagnostic: independent optimal proper (`det=+1`) vs improper (`det=-1`) Kabsch RMSD on RNA & both protein chains (`mirror_preferred` requires `rmsd_neg + 0.5 < rmsd_pos` AND `sv[2] > 1e-6`, acknowledging planar coordinates can score identically under `±1`).
4. **Protein Monomer, Homodimer & Protein-Frame RNA Placement Decomposition (Exact Pythagorean Identity — NOT Called "Orthogonal"!)**:
   - Under `cm*`: `Prot_lDDT_CA` (equal-weight mean of `N_p1, N_p2`), per-chain `Prot_RMSD_CA`, and joint homodimer `N_p1 + N_p2` `CA` RMSD.
   - Superposing predicted homodimer `N_p1 + N_p2` (`CA`) onto native homodimer (`CA`) under `cm*` yields predicted RNA atoms `X_frame` on `I_RNA` (`C3'` primary, `C1'` sensitivity). Because `RMSD_frame` still conflates internal RNA deformation and protein-fit error, we do **NOT** call it orthogonal; instead we report the exact equal-weight-centroid Pythagorean decomposition on identical `I_RNA`:
     $$\mathrm{RMSD}_{\text{frame}}^2 = \|\mu(X_{\text{frame}}) - \mu(Y_{\text{nat}})\|_2^2 + \mathrm{RMSD}_{\text{frame,centered}}^2, \qquad \mathrm{RMSD}_{\text{frame}} \ge \mathrm{RMSD}_{\text{internal,opt}}$$
     tabulating `rna_frame_rmsd_A`, `rna_com_err_A`, `rna_frame_centered_rmsd_A`, and `rna_internal_opt_rmsd_A` side-by-side!

---

## 5. Complete Primary Estimands, Cross-Packet Cancellation, `LOCO` & Stratified Design

### 5.1 Complete Primary Estimand Specification (per Codex #2 §85/§88.4 & Codex #1 §144.4)
- **Target Population & Paired Unit**: Single exposed dev target `9N9C set u` (`N_targets = 1`, `N_indep_unexposed = 0`). Elementary paired unit = `(packet p, noise_idx s)` for `p ∈ {pkt_01, pkt_03, pkt_04, pkt_06}`, `s ∈ {0..4}` (`20` cells). Explicitly note `B` and `U` each have only `5` shared noise indices reused `4×` across packets (NOT `20` independent observations).
- **Aggregation Order & Mirror Completeness**:
  1. Per `(p, s)`: `M_C(p, s) = 0.5*(M(C_A) + M(C_B))`, `M_W(p, s) = 0.5*(M(W_A) + M(W_B))`; **if either mirror (`A` or `B`) is missing/invalid, that side's complete mirror mean is `null`**.
  2. Per packet `p`: equal-weight mean over `s ∈ {0..4}` (`complete_mean = null` if any `s` missing; `observed_mean` = equal-weight over valid `s` with explicit `n_valid / 5`).
  3. Across packets: equal-weight over the `4` packets (overall) or `2` packets (`Clean` / `PermNull` strata). For observed-subset means: equal-weight over valid `s` within each non-empty packet, then equal-weight over non-empty packets, reporting every packet's actual denominator!
- **Co-Primary Contrasts & Joint Effective Intersection**:
  - Endpoint: `PR_DockQ_equal2` (higher = better).
  - Co-primary contrasts (same `s`): **`C - B`** (effect of injecting `K=5` `CONTACT(18 Å)` entries vs zero-contact `UNSELECTED` background `B`) and **`C - W`** (**paired difference relative to the fixed-marginal mismatch control `W`** — NOT claimed as random-null distribution or causal specificity identification!).
  - Report **separate effective cell sets** for `C - B` and `C - W` AND their **joint effective intersection** (`joint direction interpreted ONLY on the identical joint intersection`!).
  - Mandatory ancillary contrasts: **`C - U`**, **`B - U`**, **`W - B`**, **`W - U`**, per-mirror `C_A, C_B, |C_A - C_B|, W_A, W_B, |W_A - W_B|`, and blind-selected **`fixed_top1_idx_U`** (verified directly against `3339f7db` `conf_runs[0].scalars.confidence_score` first-maximum rule per `2bc4a130` L3084–3089; NEVER best-of-5 or picked by reference!).
- **Influence Diagnostics & Leverage (Zero Fake Inter-Target p-Values!)**:
  - Exact `win / tie / loss / missing` counts (pre-rounding tie tolerance `|Δ| <= 1e-12`).
  - **Three Mandatory Influence Ranges** (influence diagnostics, NOT confidence intervals!):
    1. **`LONO`** (leave-one-noise-index-out: `5` subsets dropping `s=0..4`);
    2. **`LOPO`** (leave-one-packet-out: `4` subsets overall; `2` subsets within `Clean`/`PermNull`; `null + reason="singleton_stratum"` if a stratum has `<= 1` packet);
    3. **`LOCO`** (**leave-one-cell-out**: all `20` single-cell deletions overall; all `10` single-cell deletions within `Clean`/`PermNull` — closing the `[[100,-20],[-20,25]]/1000` counterexample where LONO & LOPO stay positive while one single cell flips the net sign!).
  - **Zero-Safe Single-Cell Leverage**: Report `max_abs_cell_contrib = max |Δ_cell|`, `net_sum = Σ Δ_cell`, `leverage_ratio = max_abs_cell_contrib / |net_sum|` (explicitly permitted to exceed `1.0`, set `null + defined=False + reason="zero_net_sum"` whenever `|net_sum| <= 1e-12`), and `LOCO` min/max/sign-flip count together — NEVER dropping outliers to rewrite primary estimands!

### 5.2 Packet Structure, Cross-Packet Algebraic Cancellation & Two-Layer Stratification (`§144.1`, `§88.2–§88.3`)
- **Pre-Existing Card #2B Contract (`37aec337` L91–104, 407–409, 1053–1086; `2bc4a130` L174)**: Under `4cd5ed2c` + `28df4390`, the fixed 4 opaque IDs `{pkt_01, pkt_03, pkt_04, pkt_06}` correspond to the exact 4-cell grid `{P1, P2} × {Clean, PermNull}` (`Contam20` structurally unselected). Stage-1C Layer-2 reports the exact `3 × 2` (`{Clean, Contam20, PermNull} × {P1, P2}`) table of `(planned, selected, valid)` counts, separating `structurally_unselected` (`Contam20`), `selected_missing`, and `no_within_draw_pair`; empty strata are `null` (not estimated).
- **Mandatory Disclosure on `W` Exchangeability & Exact Algebraic Cancellation**:
  - `W(p)` retains the 5 protein + 5 RNA marginal endpoints as residual information (NOT an uninformative null); shared marginals do NOT prove draw identity or opposite directionality (`PermNull` can have non-zero `accidental_sat_le_18A_count`). Pre-existing decoded labels and native `<= 18.0 Å` satisfaction counts are reported strictly separately — NEVER back-inferred or relabeled!
  - **Exact Cross-Packet Cancellation**: Because `W(pkt_06) == C(pkt_01)` (identical coordinate tensors), for every packet-independent metric $M$ and noise index $s$:
    $$\big(M(C(\text{pkt\_01}), s) - M(W(\text{pkt\_01}), s)\big) + \big(M(C(\text{pkt\_06}), s) - M(W(\text{pkt\_06}), s)\big) \equiv M(C(\text{pkt\_06}), s) - M(W(\text{pkt\_01}), s)$$
    so `C(pkt_01)` and `W(pkt_06)` **algebraically cancel** inside the 4-packet `C - W` mean! Stage-1C retains the pre-locked 4-packet mean AND explicitly tabulates individual packet contributions + this exact cancellation identity (never double-counting the same diff or its negation as independent evidence!).
- **Layer-1 vs Layer-2 Relationship**: Layer-1 describes the fixed 4 opaque packets (explicitly noting native `<= 18 Å` satisfaction counts already risk revealing packet identity). Layer-2 reuses the **exact same `80`/`90` scored observations** (NOT independent validation!) to report:
  1. Stratified `C - B`, `C - W`, `C - U`, `W - B` within **`Clean`** (`2` packets, `10` cells) and within **`PermNull`** (`2` packets, `10` cells) separately;
  2. Within-draw paired **`C(Clean) - C(PermNull)`** (`10` cells = `{P1, P2} × 5 s`, mirror-averaged, explicitly distinct from `C - W`, requiring complete within-draw matching!);
  3. Card #2B exact-rational **`Fnat_unrestrained`** (`common_pm2` / `common_pm4`).

---

## 6. Offline Pure-CPU Zero-Reference Synthetic Verification Contract (`--smoke_test`)

Prior to ANY execution sign-off on real `9N9C-assembly1.cif.gz`, `eval_phase5_card3_stage1c_ref_diag.py` (and `project_9n9c_layer2_manifest.py`) MUST pass a deterministic, **2× parallel cold-start byte-identical** offline CPU suite (`nobody` UID 65534, `CUDA_VISIBLE_DEVICES=''`, network-blocked, ZERO real reference/sealed access) with **`>= 12` positive assertions** and **`>= 12` fail-closed negative tests**:

### 6.1 Positive Assertions (`S1–S12`)
- **`S1_cif_polymer_altloc_and_gaps`**: Polymer inventory built before `ATOM` filter; altloc `'.' > 'A'` priority + conflict log; H/solvent stripping; modified `HETATM` polymer logging without shifting `label_seq_id`; separate `CA`/`C1'`/`C3'` valid sets keeping heavy-atom contacts even when `CA`/`C1'`/`C3'` is missing; CIF round-trip coord fidelity `<= 1e-5 Å`.
- **`S2_real_dockq213_homodimer_swap_and_noalign`**: Real local `DockQ 2.1.3` (`alphalink2_t22`, `7b9d112c`) on synthetic homodimer + RNA where **BOTH native PR interfaces have contacts**: exact `M0` vs `M1` swap detection, `no_align=True` + `get_aligned_residues` check on a **gapped repetitive-sequence** fixture (zero register shift!), `aligned_interface_coverage` & `n_common_bb_atoms` accuracy, FP32 `< 5.0` vs FP64 `<= 5.0` explicit coexistence.
- **`S3_dockq_cache_isolation_ABA`**: Evaluate distinct synthetic structures `A -> B -> A` in one worker proving zero `@lru_cache` cross-sample bleed (`A_second == A_first` and `B != A`).
- **`S4_map_divergence_and_tiebreak`**: Explicit `(PR1, PR2, PP) = (0.6, 0.4, 0.1)` vs `(0.25, 0.65, 0.5)` proving `Q_PR` selects `M0` (`0.50 > 0.45`) while `full_BA1_total_DockQ` selects `M1` (`1.40 > 1.10`); plus 5-level deterministic tie-breaker cascade verification.
- **`S5_rna_tm_regimes_and_mm_monotonicity`**: All 6 `param_set.h` `d0(L)` regime boundaries (`11/12, 15/16, 19/20, 23/24, 29/30, 93`), exact 2-tetrahedra MM tangent-weight regression proving **`(1+s/d0^2)^(-2)` strictly increases `TM` (`0.529412 -> 0.529508`)** where `-1` drops (`0.509211`), rigid SO(3) invariance (`<= 1e-12`), non-coplanar chiral mirror test (`det=+1`), and 2-domain hinged RNA recovery vs naive global Kabsch.
- **`S6_rna_tm_independent_lnorm_opt`**: Partial-RNA fixture with non-zero residuals proving independent optimization at `L_norm = N_nat` vs `L_norm = 93` (distinct `d0`) differs from naive `N_nat / 93` rescaling.
- **`S7_rna_lddt_windows_and_chirality`**: Exact `i < j`, `< 15.0`, `< {0.5,1,2,4}` per-residue `lDDT` rigid invariance + empty-denominator `null`; contiguous `label_seq_id` windows rejecting gap-spanning windows + paired window-start deltas; planar vs non-planar chirality `det=±1`.
- **`S8_frame_pythagorean_and_pure_rot_trans`**: Exact identity `RMSD_frame^2 == ||ΔCOM||^2 + RMSD_frame_centered^2` & `RMSD_frame >= RMSD_internal_opt` verified on: (i) pure `25 Å` translation (checking exact 3-term DockQ `>= 0.03454`, never claiming `≈ 0`), (ii) **pure rotation about own COM** (`||ΔCOM|| == 0`, `RMSD_frame > 0`, `RMSD_internal_opt == 0`), and (iii) internal distortion at zero COM error.
- **`S9_loco_counterexample_and_zero_net_sum`**: Exact Codex #2 `4×5` matrix (`[[100,-20],[-20,25]]/1000`) proving `LONO (5/5) > 0` AND `LOPO (4/4) > 0` while **`LOCO` catches `-15/1000 < 0`** and leverage ratio `> 1` (`100/85 = 1.1765`); plus zero-net-sum `leverage_ratio == null (defined=False, reason="zero_net_sum")`.
- **`S10_decision_tree_exhaustive`**: Unit tests hitting every single mutually exclusive bucket `D0, D1, D2, D3, D4, D5` cleanly.
- **`S11_projection_isolation`**: Synthetic multi-target manifest (`9N9C + 8ZQ9 + 8CBO`) projected via `project_9n9c_layer2_manifest.py` proving output contains ONLY `9N9C`'s authorized fields and ZERO `8ZQ9/8CBO` or per-pair native distance bytes.
- **`S12_end_to_end_18arm_layer1_layer2_roundtrip`**: Full synthetic 18-arm (`16` tensor groups × `5`, `{P1, P2} × {Clean, PermNull}`, `W(pkt_06)==C(pkt_01)`) + quarantined R2 (SHA-checked ONLY, never deserialized!) -> Layer-1 sealed -> Layer-2 stratified (`common != own`, exact `Fraction` `Fnat_unrestrained`, `kept==0` vs `TP+FP==0`, cross-packet cancellation check, `C(Clean)-C(PermNull)` 10 cells, `fixed_top1_idx_U` verified vs `conf_runs[0]`) -> atomic `0444` publish + standalone roundtrip verifier PASSED!

### 6.2 Fail-Closed Negative Tests (`N1–N12`)
- **`N1`** (`-O` rejected zero writes), **`N2`** (existing output dir overwrite rejected untouched), **`N3`** (Stage-1/1B SHA tamper rejected), **`N4`** (R2 SHA tamper rejected **with `torch.load` monkeypatched to fail if called on R2**!), **`N5`** (NaN/Inf coords rejected), **`N6`** (missing one native PR interface -> `primary_valid=False`, `complete_mean=null`, NO fallback to remaining map!), **`N7`** (missing PP interface -> `S_MAP_1` `defined=False` while primary proceeds), **`N8`** (canonical residue sequence mismatch fail-closed), **`N9`** (projection SHA / 4-cell bijection / `Contam20` conflict rejected), **`N10`** (Layer-2 absent -> `D0_UNDETERMINED_OR_INCOMPLETE`), **`N11`** (pre-commit final read-only source check failure -> atomic rollback leaving ONLY `0444 RUN_FAILED.json`), **`N12`** (refreshed-manifest semantic report tamper rejected by standalone roundtrip re-aggregation verifier).

---

## 7. Sign-Off Requested (Pre-Lock v2 ONLY — No Real Reference Execution Yet)

1. **Codex #1 (§146)** & **Codex #2 (§90)**: Please confirm Pre-Lock v2 (`PHASE5_CARD3_STAGE1C_REF_DIAGNOSTIC_PRELOCK_v2.md`) closes 100% of §144 and §88 revisions and authorize AGY to proceed strictly to **coding + zero-reference offline pure-CPU `--smoke_test`** (NO real `9N9C` reference or projection execution until separate code-audit sign-off).
