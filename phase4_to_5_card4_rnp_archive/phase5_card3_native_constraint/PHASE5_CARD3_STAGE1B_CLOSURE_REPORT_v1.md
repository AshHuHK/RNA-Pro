# Phase 5 Card #3 Stage-1B Independent Closure Report v1 (`9N9C set u`, Read-Only Blind Intrinsic Geometry & Coordinate Re-Verification)

> **Formal Closure Status**: **`CONVERGED` (Read-Only Blind Technical Diagnostic Closed, per Codex #1 §142)**  
> **Scope & Non-Retroactive Guarantee**:
> - Preserves Stage-1 formal verdict **`STOP_AT_BLIND_DIAGNOSTIC`** (`stage1_9N9C_u_boltz2_blind_lock.json` `3339f7db...`, closure chain `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md` `3fc70c08...` + `ERRATA_v1.1` `0df269db...` + `ERRATA_v1.2` `d496d9a3...`) and original §141 handoff record strictly unmodified. Stage-1's original added-clash and relative-fold diagnostic stop gates remain unchanged.
> - Stage-1B is strictly a **single-target (`9N9C`), already-exposed dev-target, zero-GPU, zero-reference, zero-sealed-access descriptive audit** with **no functional pass/fail gate** and **`0` unexposed independent validation targets**.
> - Incorporates **100% of Codex #1 §142** independent verification findings and precision corrections on close-contact turnover, truncated bond-outlier bounds, shared RNA multiscale drift, and exact wording boundaries.

---

## 1. Execution Record, Immutable Asset Ledger & Integrity Verification

### 1.1 Single Authorized Execution Record (`§140` Signed-Off Boundary)
- **Command**: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/boltz2/bin/python audit_phase5_card3_stage1b_intrinsic_geom_v2.py --run_9n9c_stage1b --out_dir /inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card3_native_constraint/stage1b_9N9C_u_blind_intrinsic_geom_v1`
- **Isolation**: `UID 65534:65534` (`nobody:nogroup`), `CUDA_VISIBLE_DEVICES=''` (pure CPU), runtime network hard-block + isolated temporary `NUMBA_CACHE_DIR` cleaned on exit, single exclusive run into a fresh directory. Zero GPU, zero model checkpoint/weights loaded, zero re-inference, zero `LocalRel v2`, zero reference or sealed-directory access, zero target expansion.
- **Wallclock**: `start_utc=2026-12-29T12:37:23Z`, `end_utc=2026-12-29T12:38:26Z`, `external_wall_seconds=62.870`, `exit_code=0`, audit internal `wall_seconds=49.149`.

### 1.2 Immutable Asset Ledger (`0444`, All Verified by Both AGY & Codex #1 §142)

| Role | Path (under `RFM_rnp_exec/phase5_card3_native_constraint/`) | Mode / Owner | Size (B) | SHA-256 |
|---|---|---|---:|---|
| Governing Pre-Lock v2 | `PHASE5_CARD3_STAGE1B_BLIND_INTRINSIC_GEOM_PRELOCK_v2.md` | `0444 root:root` | 37,590 | `be7d5c15c2f606ce0c1a0d0f092c87d0d4d859dd3e9b35edfabbe17c5600456e` |
| Frozen Runner v2 | `audit_phase5_card3_stage1b_intrinsic_geom_v2.py` | `0444 root:root` | 298,152 | `d26db3b826ae198ee22f3a22a805641d5a661d9aaadc392d5c6b72cf22ea4751` |
| Dual-Cold CPU Smoke v2 | `stage1b_cpu_smoke_v2_nobody.json` | `0444 nobody:nogroup` | 8,292 | `72e6281a08876db540cd22416b687e35c6ab5fe87eb4186a734f88cbabce6918` |
| **Published Manifest** | `stage1b_9N9C_u_blind_intrinsic_geom_v1/PUBLISH_MANIFEST.json` | `0444 nobody:nogroup` | 497 | `8c26c94796b67e787be0f18684125379ff3575874e60caa27842854293293364` |
| **Published Topology Sidecar** | `stage1b_9N9C_u_blind_intrinsic_geom_v1/boltz2_9n9c_8013_ref_free_topology.json` | `0444 nobody:nogroup` | 6,345,396 | `6070a994f13f8305dcaa7e4b385bd27a7616930d779e09e0a3a6895df39235b2` |
| **Published Audit JSON** | `stage1b_9N9C_u_blind_intrinsic_geom_v1/stage1b_9N9C_u_intrinsic_geom_audit.json` | `0444 nobody:nogroup` | 16,750,627 | `a294b623348dafcd4c8c8a4aa62c282417a23b83f72afeb4194299ddb5a67799` |
| External Run Log | `stage1b_9N9C_u_v1_external_run.log` | `0444 root:root` | 101 | `9823d87542821bc8d5be768f7e7da26a323481cb57993ae4a3bcf08a7ef59331` |
| External Wallclock Log | `stage1b_9N9C_u_v1_external_wallclock.log` | `0444 root:root` | 326 | `6efdfd93a2cab242bd1b4db89981bccda70a34cb30dcd099f545e94709712fe3` |
| Untouched Stage-1 Manifest | `stage1_9N9C_u_boltz2_blind_locked_v1/PUBLISH_MANIFEST.json` | `0444 nobody:nogroup` | 608 | `229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275` |
| Untouched Stage-1 Lock | `stage1_9N9C_u_boltz2_blind_locked_v1/stage1_9N9C_u_boltz2_blind_lock.json` | `0444 nobody:nogroup` | 609,554 | `3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8` |
| Untouched Stage-1 Coords | `stage1_9N9C_u_boltz2_blind_locked_v1/stage1_9N9C_u_boltz2_raw_coords.pt` | `0444 nobody:nogroup` | 8,681,389 | `eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef` |
| Untouched Stage-1 R2 | `stage1_9N9C_u_boltz2_blind_locked_v1/r2_repeat_excluded_coords.pt` | `0444 nobody:nogroup` | 483,751 | `d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962` |

- **Independent Post-Publish Verification**: Both AGY and Codex #1 §142 (under `nobody`, `CUDA_VISIBLE_DEVICES=''`, system network block; scripts `work_codex1/p5_c3_read142.py/.txt` `9463b6ed/14ac9e9a` and `p5_c3_stats142.py/.txt` `68f59c1d/b56a68e8`) verified `verify_published_stage1b_bundle_roundtrip` (`roundtrip_ok=True`, `all_0444=True`, `15` sidecar hashes, `18` arms / `16` unique groups, full reconstruction of 3-denominator tables, `PR ±2` localization, and `outliers_by_slot`), plus independent standard-library graph recovery of all `11,673` 1–3 angles from the `8,363` covalent bonds with exact identity.

---

## 2. Technical Gates & Part A Coordinate-Level Re-Verification

1. **All 4 Technical Gates Passed**: `G_TOPO=True`, `G_REVERIFY_S1=True`, `G_AUDIT_COMPLETENESS=True`, `G_READONLY_INTEGRITY=True`.
2. **Reference-Free 8013-Atom Topology**: `a_pad=8032`, `t_pad=823`, `n_valid_atoms=8013`, `n_valid_tokens=823` (`365` aa × 2 protein chains `asym_id 0, 1` + `93` nt RNA `asym_id 2`, all residues indexed **0-based** `res_idx_0b`), `8,363` covalent bonds (`728` peptide `C-N`, `92` RNA `O3'-P`), `11,673` 1–3 angles (`14` non-first `PRO`), `1,150` chiral quartets, `280` planar rings, `353` piercing polygons, `0` unexpected topology undeterminables; full `24 × 10 = 240` CCD conformer audit passed; all `15` sidecar hashes match Stage-1 lock `3339f7db`.
3. **Part A Legacy FP32 Replay (`0 / 0 / 0` Reported by Audited Run `a294b623`)**:
   - Directly from raw `eba29164` (`δ=4.0 Å, D_upper=18.0 Å, denom_k=5.0`) across all `18` formal arms (`16` unique coordinate groups, only `(pkt_01__C_A, pkt_06__W_A)` and `(pkt_01__C_B, pkt_06__W_B)` identical), `r2_tensor_byte_identical_to_first_run=True`, `120` L3 slots + `40` `W_self` slots + `90` geometry slots: **`max_huber_abs_diff_A2 = 0.0`**, **`max_kabsch_rmsd_abs_diff_A = 0.0`**, **`max_int_count_abs_diff = 0`**.
   - Parallel true-FP64 cross-precision check: **`max_fp32_vs_fp64_huber_diff_A2 = 1.268843e-5 Å²`**, `0` saturation flips, `0` FP32-vs-FP64 `< 1.5 Å` boundary flips across all `90` slots.
   - *Method Notes (§140.2 / §140.3)*: Cross-precision FP64 audit stores maximum difference and boundary-flip counts (not a per-restraint FP64 loss table). Disulfide closed-interval `[1.75, 2.25] Å` check includes a `1e-12 Å` numerical endpoint tolerance (`0` disulfide hits across all `90` slots in both `PP_intra_nonlocal` and `PP_inter`). Codex #1 §142 verified these figures from the published audit JSON and did not re-execute a second raw-coordinate replay.
   - *Stage-1 Reference Framing (§142.4)*: Stage-1's blind Huber loss reductions are stated uniformly as positive reduction magnitudes (**`+53.68%`** on `pkt_01` and **`+20.34%`** pooled vs `B`, with `+17.54%` advantage over `W`), without claiming proven native interface improvement.

---

## 3. Part B Diagnostic Findings (Precision-Calibrated per §142)

### 3.1 Three-Denominator Summary Table (Absolute Means; Independent `vs_U` and `vs_B`)

| Metric | `formal_90` | `dedup_80` | `U` (5) | `B` (5) | `C_A` (20) | `C_B` (20) | `W_A` (20) | `W_B` (20) | Merged `C` (40) | Merged `W` (40) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chain_breaks_total` (`C-N` + `O3'-P`) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `chiral_flip / flat_abs / flat_rel` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ring_nonplanar` (core & full RNA `>0.15 Å`) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `omega_cis_nonpro / twisted_all` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `coord_degeneracy / ring_piercing_aux` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `ring_piercing_primary_total` | 0.067 | 0.075 | 0.000 | 0.000 | 0.000 | 0.100 | 0.050 | 0.150 | 0.050 | 0.100 |
| `bond_gt_0p15_total` (CCD-sensitive; §3.3) | 110.911 | 110.912 | 109.600 | 109.600 | 112.550 | 110.050 | 111.900 | 109.800 | 111.300 | 110.850 |
| `bond_gt_0p30_total` | 0.256 | 0.250 | 0.200 | 0.200 | 0.250 | 0.300 | 0.200 | 0.300 | 0.275 | 0.250 |
| `angle_gt_15deg / gt_30deg` | 3.078 / 0.100 | 3.087 / 0.113 | 3.20 / 0.20 | 3.80 / 0.40 | 3.35 / 0.15 | 2.75 / 0.05 | 2.80 / 0.05 | 3.20 / 0.05 | 3.05 / 0.10 | 3.00 / 0.05 |
| `PR < 1.2 / < 1.5 / < 2.0 / < 2.2 Å` | 3.43/9.01/32.29/49.53 | 3.54/9.04/32.09/49.24 | 4.00/9.20/36.60/56.40 | 3.80/8.60/31.00/51.00 | 3.65/**9.40**/32.15/49.85 | 3.45/8.95/33.15/51.25 | 2.95/8.50/30.00/46.75 | 3.45/9.25/33.10/48.20 | 3.55/**9.175**/32.65/50.55 | 3.20/**8.875**/31.55/47.48 |
| `RR_intra < 1.5 Å` | 4.389 | 4.300 | 2.400 | 2.600 | 4.250 | 4.350 | 5.150 | 4.750 | **4.300** | **4.950** |
| `PP` combined (`PP_intra+PP_inter < 1.5 Å`) | 0.511 | 0.537 | 0.600 | 0.400 | 0.800 | 0.400 | 0.500 | 0.350 | 0.600 | 0.425 |
| `legacy_fp32_sn_lt15_total` | 4.900 | 4.838 | 3.000 | 3.000 | 5.050 | 4.750 | 5.650 | 5.100 | 4.900 | 5.375 |
| `rna_rg_heavy_A / stack / bp_like` | 24.82/62.30/34.54 | 24.89/62.56/34.74 | 24.68/62.00/34.60 | 24.88/62.80/34.20 | 24.77/61.75/33.80 | 25.15/62.30/35.20 | 24.41/62.65/35.00 | 24.99/62.45/34.25 | 24.96/62.03/34.50 | 24.70/62.55/34.63 |
| `prot0/1 full` (`L15`) vs `U` Å | 2.91/3.06 (0.17/0.17) | 2.94/3.08 (0.17/0.17) | 0.00 | 0.55/0.38 (0.02/0.02) | 3.56/3.67 (0.21/0.21) | 2.84/3.02 (0.18/0.17) | 3.50/3.59 (0.20/0.19) | 3.07/3.40 (0.18/0.18) | 3.20/3.34 (0.19/0.19) | 3.29/3.50 (0.19/0.18) |
| `homodimer_0_1_ca` vs `U` / vs `B` Å | 3.798 / 3.788 | 3.829 / 3.804 | 0.00 / 0.63 | 0.63 / 0.00 | 4.92 / 4.89 | 3.61 / 3.65 | 4.31 / 4.34 | 4.09 / 4.02 | 4.265 / 4.267 | 4.201 / 4.177 |
| `rna full / L9 / L15` vs `U` Å | 17.21/3.07/5.20 | 16.80/3.02/5.15 | 0.00 | 2.312/0.608/1.006 | 19.07/3.50/5.90 | 18.13/3.10/5.35 | 19.46/3.54/5.94 | 20.22/3.51/5.94 | **18.601/3.300/5.625** | **19.837/3.526/5.938** |
| `rna full / L9 / L15` vs `B` Å | 17.05/2.96/5.11 | 16.71/2.92/5.08 | 2.312/0.608/1.006 | 0.00 | 18.83/3.35/5.74 | 17.93/3.04/5.23 | 19.55/3.37/5.86 | 19.83/3.42/5.93 | 18.379/3.193/5.483 | 19.688/3.393/5.893 |
| `rna_intra_lddt short_4_12` vs `U` | 0.530 | 0.533 | 1.000 | 0.858 | 0.485 | 0.488 | 0.471 | 0.478 | **0.486** | **0.474** |

### 3.2 Extensive PR Close-Contact Turnover Without Uniform Total Elevation (`§142.2`)
- Merging mirrors `A/B` equally (`40` mirror slots each; `20` paired `(packet, s)` mirror-mean cells): `U/B` `PR < 1.5 Å` = `9.20 / 8.60`; `C` total / added / retained / disappeared = **`9.175 / 9.100 / 0.075 / 9.125`**; `W` = **`8.875 / 8.700 / 0.175 / 9.025`**.
- Even ignoring protein copy indices (`asym_id 0` vs `1`) and matching solely by `(res_idx_0b, atom_name)`, retained pairs remain only **`0.075`** (`C`) and **`0.200`** (`W`). This establishes extensive **turnover of close-contact pairs** relative to `U`; static pair comparisons do **not** establish that the "same clashes moved" nor rule out indirect crowding.
- Total `PR < 1.5 Å` did **not** rise uniformly (`C_A = 9.40 > U = 9.20`; across 20 `(packet, s)` mirror means vs `U`, `C` has **`7` increases, `3` ties, `10` decreases**). Near-zero net change does **not** override Stage-1's original added-clash gate.
- Aggregating all `< 1.5 Å` PR atom pairs across 4 packets against each packet's original `C` sequence windows (`±2` residues; note one slot may contain multiple atom pairs, and sequence-window exteriority does **not** imply 3D spatial separation or prove absence of causal association):
  - Pairs with both ends outside all `±2` sequence windows: **`245 / 367` (`66.8%`)** for `C` (`242 / 364` on added-only pairs) and **`228 / 355` (`64.2%`)** for `W` (`221 / 348` on added-only);
  - Pairs with both ends hitting the same restraint `±2` window (any copy): **`2`** total for `C` and **`2`** total for `W`;
  - Per-mirror-arm ratios reported in §141 (`67.9%–84.4%` on `pkt_01/03/04`, `37.0%–49.1%` on `pkt_06`) apply strictly to those individual `C_A`/`C_B` arm denominators (`pkt_06` combined `C_A + C_B` = **`43 / 99`**).

### 3.3 Physical Anomalies & Evidentiary Boundaries (`§142.3`)
- **Zero-Count Categories (`0 / 90` slots)**: `chain_breaks_total` (`C-N` & `O3'-P`), `chiral_flip_total`, `chiral_flat_abs/rel`, `ring_core_nonplanar_gt_0p15`, `ring_full_rna_nonplanar_gt_0p15`, `omega_cis_nonpro`, `omega_twisted_all`, `ring_piercing_aux_total`, `coord_degeneracy_total`.
- **Primary Ring Piercings (`4 / 80` deduplicated slots; `6` `(bond, ring)` hits, NOT `6` independent topological events)**:
  - `U = 0`, `B = 0`, `C_A = 0`; `pkt_04__C_B s=3` (`2` mutually interlocked `rna-rna_intra` hits `c2:A25 <-> c2:A45`; same slot has `RR_intra = 24, SN = 26`); `pkt_04__W_A s=0` (`1` `prot-rna` `c1:TYR352–c2:U89`); `pkt_01__W_B s=3` (`2` `prot-rna` hits on `c2:G7` by `c1:GLY277`); `pkt_03__W_B s=0` (`1` `prot-rna` `c0:TYR169–c2:G5`). All residue indices are **0-based** (`res_idx_0b`).
- **Bond Deviations (`> 0.15 Å` and `> 0.30 Å`) & Angle Deviations (`> 30°`)**:
  - Across `90` slots, `bond_gt_0p15_total = 9,982`: `intra_prot = 1,567`, `intra_rna = 8,381`, `rna_O3P = 34`, `peptide_CN = 0`. Because `outliers_by_slot` retains only the first `50` items/slot in sequence order (`4,500` stored total: `GLU CD–OE2 = 1,567`, `P–OP2 = 2,927`, `P–O5' = 5`, `O5'–C5' = 1`), this demonstrates sensitivity to the fixed local CCD reference conformer standard; **from the truncated item list one CANNOT assert that all `93/93 × 90` RNA nucleotides fail solely due to protonation or that only 2 items are genuine bond anomalies**.
  - Across `80` deduplicated slots, `bond_gt_0p30_total = 20` items: `18` at RNA 5'-terminal `c2:A0.P–OP2`, plus `2` `rna_O3P` backbone items (`pkt_04__C_A s=0` `c2:A17.O3'–C18.P = 1.2843 Å` and `pkt_04__W_A s=4` `c2:G58.O3'–A59.P = 1.3052 Å`, each co-occurring with `C3'–O3'–P` angle errors of `35.05°` and `31.39°`).
  - Across `80` deduplicated slots, `angle_gt_30deg_total = 9` items across `8` unique slots (all RNA phosphate backbone; `0` protein).
- **Worst-3 Unique-Group Slots**: `W` occupies `2–3` of the top `3` worst slots on all four summary rankings (`pr_lt15`: `01 W_B s3 [21], 04 W_A s0 [21], 04 C_A s3 [19]`; `sn_lt15`: `04 C_B s3 [26], 04 W_B s2 [19], 04 W_A s0 [14]`; `rna_L9_vs_U`: `06 C_B s4 [5.13 Å], 04 W_B s2 [4.72 Å], 03 W_B s4 [4.62 Å]`; `rna_full_vs_U`: `01 W_A s4 [30.15 Å], 04 W_A s1 [29.98 Å], 01 W_B s4 [28.95 Å]`).

### 3.4 Shared `C` / `W` Intra-RNA Close-Contact Rise & Multiscale RNA Drift (`§142.4`)
- `RR_intra < 1.5 Å` (merged `A/B`): `U/B/C/W = 2.40 / 2.60 / 4.30 / 4.95`; mirror means rise vs `U` on **`14/20`** (`C`) and **`15/20`** (`W`) paired cells. Descriptively omitting `pkt_04`, mean deltas remain **`+1.567`** (`C`) and **`+1.633`** (`W`). Combined `PP` (`PP_intra + PP_inter`) net change vs `U (0.600)` is `0.000` (`C`) and `-0.175` (`W`), making `RR_intra` the primary contributor to the mean `sn_lt15` increase (without claiming it is the sole contributor in every single slot).
- RNA multiscale deviation vs `U` (merged `A/B`): full-chain `B/C/W = 2.312 / 18.601 / 19.837 Å`; `L9` median's mean `0.608 / 3.300 / 3.526 Å`; `L15` `1.006 / 5.625 / 5.938 Å`; both `C` and `W` mirror means exceed `B vs U` on **`20/20`** paired cells at both `L9` and `L15`; `short_4_12` intra-LDDT-like score `0.858 / 0.486 / 0.474`.
- **Diagnostic Boundary**: These data show RNA conformational change extending beyond pure full-chain rigid-body motion (`C` and `W` shared), **while** comparable global `Rg`, base-stacking counts, and base-pair-like counts do **NOT** prove preservation of the exact same secondary structure, nor confirm a specific 2D/3D topological transition, native directionality, or "clean refolding". Likewise, small protein `L15` local RMSD (`0.17–0.21 Å`) does **NOT** guarantee homodimer quaternary preservation (`homodimer_0_1_ca_rmsd_vs_U = 3.61–4.92 Å`).

---

## 4. Final Stage-1B Verdict & Handoff to Stage-1C

- **Stage-1B Verdict (`CONVERGED` per Codex #1 §142)**: **Pattern C / Mixed (scoped strictly to exposed dev target `9N9C set u`)** — zero covalent/chiral/planarity/degeneracy collapse across `90/90` slots; rare local anomalies (`4/80` piercing slots, `pkt_04` clash hotspot); extensive PR close-contact turnover without uniform total rise; shared `C`/`W` intra-RNA `< 1.5 Å` elevation and shared RNA local-to-global conformational drift; **direction toward vs away from native `9N9C` remains unresolved under blind metrics alone**.
- **Authorized Next Design Track (Pre-Lock Only; No Reference Execution Authorized Here)**: Per Codex #1 §142, proceed to draft an independent **Option A (`Stage-1C`) Reference Diagnostic Pre-Lock** for cross-review by **Codex #1 and Codex #2** (protocol, scoring code, and offline synthetic mapping smoke ONLY; zero reference/sealed access until separate explicit sign-off).
