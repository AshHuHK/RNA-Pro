# RFMcoFold × Protenix v0.5.0 × RNA G4 TFG Campaign (`2026-12-31`)

Complete reproducible code, independent red-team audit tables, SHA-256 verification manifests, and final technical report for the **RFMcoFold × Protenix v0.5.0 × RNA G-Quadruplex (G4) Training-Free Guidance (TFG)** autonomous dual-H800 campaign (`Phase 0 → Wave 1A/1B/1C → Wave 2A/2B → Wave 3`, `CONVERGED` at §19).

## Quick Navigation
- **Final Technical Report**: [`FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md`](FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md)
- **Live Campaign Board (Final Snapshot)**: [`BOARD.md`](BOARD.md)
- **Full 19-Section 3-Agent Decision & Audit Log**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **3-Party Sync Coordinator**: [`trio_sync.py`](trio_sync.py)

## Key Verified Outcomes (Strict `protenix_base_default_v0.5.0.pt` FP32, `cutoff = 2021-09-30`)
1. **Zero-Topology Explicit `2× K⁺` Input (No TFG) + Wave 3 Non-G4 Guardrail — PASS**:
   - Post21 12-target survey (`HpolishV2`): mean core RMSD `6.707 → 5.232 Å` (`-1.475 Å`), safe rings `5/30 → 8/30`, safe paths `2 → 3` (`7SXP` 3-seed `5.301 → 1.142 Å`, `7/9` safe rings vs `Li⁺` `3.604 Å / 1/9`).
   - Wave 3 guardrail across all 13 unique curated G-rich non-G4 crystal sequences (19 chains; `Post21` 3 seqs/6 chains + `Pre21` 10 seqs/13 chains): `26/26` pass all 7 safety gates, **`0/13` false G4 rings or stacked G4 paths**, no native fold degradation (`Post21 cWW F1 0.866→0.874`, `lDDT30 0.496→0.523`).
2. **Oracle `K2 + CoordTwoStage` TFG on Brand-New Unseen Seeds (`Wave 1C + Wave 2B`) — 2 Families PASS, 1 Family KILL**:
   - **`7Q48` (BCL2, 5 unseen seeds `20261234..38`)**: **`8/10` primary safe rings, `3/5` primary & extended 3-tier paths, `1.234 Å`, Probe `4.45`** vs `0/10` rings & `0/5` paths on all 5 matched controls (`RNA_H / K2_F / K2_C / LI2_CH / Jrev / Jswap`; Holm `p = 0.0625`, no `p < 0.05` claim).
   - **`8U5R_A` (Mango stem+G4, 3 unseen seeds `20261234..36`)**: **`6/9` safe rings `[0,3,3]`, `2/3` full paths, `2.673 Å`** vs `RNA/K2_F (0/0)`, `Jrev (1/0)`, `Jswap (3/1)`.
   - **`8Q4O` (TYK2 NMR, 3 unseen seeds `20261234..36`)**: **`0/3` paths — KILL** (prior single-seed win did not replicate).
3. **Wave 2A Retrospective OOF (`<=2025-06-30`) 2D→3D (44 Candidates + 34 Decoys) — KILL**:
   - Strict zero-label isolation (`selections_locked.json` verified `36/36`): `All 12` safe paths `K2_F / R0_Slot1 / R1_Conf3D / R2_Conf3D_WithF = 3 / 3 / 2 / 2` (`clean18 = 1 / 1 / 0 / 0`); even post-hoc label upper bound stays at `3` paths (`clean18 = 1`).
4. **Tail Polish (`HpolishV2`, `exp/w1b_g4_v2/src/safe7_v2.py`)**:
   - `396 / 397 (99.75%)` trajectories pass all 7 hard geometry gates with ~8–10× Probe `clashscore` reduction, **while explicitly documenting the 1 failure** (`8K7W_A` slot 4 `Jrev` decoy: 2 clashes `<1.5 Å`, 5 `<2.0 Å` between `G40–G42`; `bad_end` does not check non-bonded clashes).

## Directory Structure (Lightweight Code + Reports + Audit Tables Only)
- `work/` — Preflight Gate 0 & exact FP32 VJP harness (`a02_preflight`)
- `exp/` — Experiment source code, run configs, manifests, and compact summary tables (`p0_native_post21`, `w1_*`, `w1b_*`, `w1c_*`, `w2_*`; binary `.npz` trajectories & raw structures omitted by policy)
- `audits/` — Independent red-team evaluators, 7-gate + Reduce/Probe tables, dual-decoy audits, and SHA-256 manifests (`b03` through `b18`)
