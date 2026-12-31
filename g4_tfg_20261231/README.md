# RFMcoFold × Protenix v0.5.0 × RNA G4 TFG Campaign (`2026-12-31`, Final §26)

Complete reproducible code, independent red-team audit tables, SHA-256 verification manifests, §19 precision errata, and final technical report for the **RFMcoFold × Protenix v0.5.0 × RNA G-Quadruplex (G4) Training-Free Guidance (TFG)** autonomous dual-H800 campaign (`Phase 0 → Wave 1 → Wave 2 → Wave 3 → Wave 4A`, `CONVERGED` at §26).

## Quick Navigation
- **Final Technical Report (with Wave 4A + §19 Errata)**: [`FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md`](FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md)
- **Live Campaign Board (Final Snapshot)**: [`BOARD.md`](BOARD.md)
- **Full 26-Section 3-Agent Decision & Audit Log**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **Independent §19 Precision Errata & Replay Script**: [`audits/codex_b_report_check/ERRATA.md`](audits/codex_b_report_check/ERRATA.md)
- **3-Party Sync Coordinator**: [`trio_sync.py`](trio_sync.py)

## Key Verified Outcomes (Strict `protenix_base_default_v0.5.0.pt` FP32, `cutoff = 2021-09-30`)
1. **Zero-Topology Explicit `2× K⁺` Input (No TFG) + Wave 3 Non-G4 Guardrail — PASS**:
   - Post21 12-target survey (`HpolishV2`): mean core RMSD `6.707 → 5.232 Å` (`-1.475 Å`, 9/12 improved), safe rings `5/30 → 8/30`, safe paths `2 → 3` (`7SXP` 3-seed polished RNA/K2/LI2 = `5.343 / 1.142 / 3.634 Å`, safe rings `0/9 · 7/9 · 1/9`; `K2 vs LI2` exact two-sided `p = 0.25`, no significance claim).
   - Wave 3 guardrail across all 13 unique curated G-rich non-G4 crystal sequences (19 chains): `26/26` pass all 7 safety gates, **`0/13` false G4 rings or stacked G4 paths**, no native fold degradation (`Post21 cWW F1 0.866→0.874`, `lDDT30 0.496→0.523`, `C1' RMSD 8.867→8.502 Å`).
2. **Oracle `K2 + CoordTwoStage` TFG (Directed 2D Graph) on Unseen Seeds (`Wave 1C + Wave 2B`) — 2 Families PASS, 1 Family KILL**:
   - **`7Q48` (BCL2, 5 unseen seeds `20261234..38`)**: **`8/10` primary safe rings, `3/5` primary & extended 3-tier paths, `1.234 Å`, Probe `4.45`** vs `0/10` rings & `0/5` paths on all 5 pre-registered controls + `K2_ExplicitCoord` (Holm `p = 0.0625`, no `p < 0.05` claim).
   - **`8U5R_A` (Mango stem+G4, 3 unseen seeds `20261234..36`)**: **`6/9` safe rings `[0,3,3]`, `2/3` full paths, `2.673 Å`** vs `RNA/K2_F (0/0)`, `Jrev (1/0)`, `Jswap (3/1)`.
   - **`8Q4O` (TYK2 NMR, 3 unseen seeds `20261234..36`)**: **`0/3` paths — KILL**.
3. **Wave 2A Retrospective OOF Directed 2D→3D (44 Candidates + 34 Decoys) — KILL**:
   - `All 12` safe paths `K2_F / R0_Slot1 / R1_Conf3D / R2_Conf3D_WithF = 3 / 3 / 2 / 2` (`clean18 = 1 / 1 / 0 / 0`); zero new complete safe paths added.
4. **Wave 4A (Scenario A: Confirmed-G4 Unordered Core-G Set + `K⁺` Topology-Free Self-Assembly TFG) — KILL (Wave 4B Stopped)**:
   - Tested both ideal unordered DMS-N7 core-G sets (`A1_DMS_ext`) and zero-label `RFMcoFold v4` OOF core-G sets (`A2_RFM_m` recovering **`121/124 (97.6%)`** extended core Gs, 8/11 exact whole-set; plus tier-free `A2_RFM_Slot1`) using exact 34,650 8+8 ion coordination + exact dynamic 4-cycle cover (`SetAssemblyV1`, cross-GPU shuffled-order `max_diff = 0.0 Å`).
   - All 3 branches matched unguided `K2_F` at **`8/30` rings & `3/12` paths (`clean18 3/18`, `1/7`)** with **`0` new paths** (`7Q48` & `8U5R_A` both `0` rings; dynamic 8+8 partition switched on `486/845` steps and aligned with dynamic 4-cycles on only `29.4%` of steps).
5. **Tail Polish (`HpolishV2`, Wave 1B–4A Deduplicated)**:
   - `470 / 473 (99.37%)` trajectories pass all 7 hard geometry gates (`396/397` Wave 1B–3 + `74/76` Wave 4A), explicitly documenting **3 counterexamples** where `bad_end == 0` missed residual `<2.0 Å` heavy-atom clashes (`8K7W_A Jrev`, `8F0N_A Slot1 T`, `8F0N_A Slot1 J_max T`).
