# RFMcoFold × Protenix v0.5.0 × RNA G4 TFG Campaign (`2026-12-31`, Final §33)

Complete reproducible code, independent red-team audit tables, SHA-256 verification manifests, §19/§26 errata & notes, and final technical report for the **RFMcoFold × Protenix v0.5.0 × RNA G-Quadruplex (G4) Training-Free Guidance (TFG)** autonomous dual-H800 campaign (`Phase 0 → Wave 1 → Wave 2 → Wave 3 → Wave 4A → Wave 5A`, `CONVERGED` at §33).

## Quick Navigation
- **Final Technical Report (Phase 0 → Wave 5A)**: [`FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md`](FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md)
- **Live Campaign Board (Final Snapshot)**: [`BOARD.md`](BOARD.md)
- **Full 33-Section 3-Agent Decision & Audit Log**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **Independent §19 Errata & §26 Scope Note**: [`audits/codex_b_report_check/ERRATA.md`](audits/codex_b_report_check/ERRATA.md), [`audits/codex_b_report_check26/NOTE.md`](audits/codex_b_report_check26/NOTE.md)
- **3-Party Sync Coordinator**: [`trio_sync.py`](trio_sync.py)

## Key Verified Outcomes (Strict `protenix_base_default_v0.5.0.pt` FP32, `cutoff = 2021-09-30`)
1. **Zero-Topology Explicit `2× K⁺` Input (No TFG) + Wave 3 Non-G4 Guardrail — PASS**:
   - Post21 12-target surveys (`HpolishV2`): mean core RMSD `6.707 → 5.232 Å` (`20261231`, `-1.475 Å`, 9/12 improved) and `7.103 → 5.334 Å` (`20261239`, `-1.769 Å`); `7SXP` 3-seed polished RNA/K2/LI2 = `5.343 / 1.142 / 3.634 Å` (safe rings `0/9 · 7/9 · 1/9`; `K2 vs LI2` exact two-sided `p = 0.25`, no significance claim).
   - Wave 3 guardrail across all 13 unique curated G-rich non-G4 crystal sequences (19 chains): `26/26` pass all 7 safety gates, **`0/13` false G4 rings or stacked G4 paths**, no native fold degradation (`Post21 cWW F1 0.866→0.874`, `lDDT30 0.496→0.523`, `C1' RMSD 8.867→8.502 Å`).
2. **Oracle `K2 + CoordTwoStage` TFG (Directed 2D Graph) on Unseen Seeds (`Wave 1C + Wave 2B`) — 2 Families PASS, 1 Family KILL**:
   - **`7Q48` (BCL2, 5 unseen seeds `20261234..38`)**: **`8/10` primary safe rings, `3/5` primary & extended 3-tier paths, `1.234 Å`, Probe `4.45`** vs `0/10` rings & `0/5` paths on all 5 pre-registered controls + `K2_ExplicitCoord` (Holm `p = 0.0625`, no `p < 0.05` claim).
   - **`8U5R_A` (Mango stem+G4, 3 unseen seeds `20261234..36`)**: **`6/9` safe rings `[0,3,3]`, `2/3` full paths, `2.673 Å`** vs `RNA/K2_F (0/0)`, `Jrev (1/0)`, `Jswap (3/1)`.
   - **`8Q4O` (TYK2 NMR, 3 unseen seeds `20261234..36`)**: **`0/3` paths — KILL**.
3. **Wave 2A Retrospective OOF Directed 2D→3D — KILL**: `All 12` paths `K2_F / R0 / R1 / R2 = 3 / 3 / 2 / 2` (`clean18 = 1 / 1 / 0 / 0`).
4. **Wave 4A (Scenario A: Dynamic Unordered Core-G Set + `K⁺`) — KILL**: `RFM_m` hit `121/124 (97.6%)` extended core Gs, yet all 3 branches (`A1_DMS_ext`, `A2_RFM_m`, `A2_RFM_Slot1`) matched `K2_F` at `8/30` rings & `3/12` paths (`0` new paths).
5. **Wave 5A (Fresh Seed `20261239`: Static Multi-Candidate Enumeration `P6` & `P6+2` + Zero-Label 3D Self-Consistency) — KILL Primary, Wave 5B Stopped**:
   - Primary `P6 + R_SelfCmd`: `8/30` rings, `2/12` paths (`clean18 3/18, 0/7`) vs `K2_F` `7/30, 2/12` → **KILL**.
   - Expanded `P6+2 + R_SelfCmd`: `9/30, 3/12`, adding ONLY high-baseline `7SXP` slot 8 (`K2_F` already `1.165 Å / 11/12` edges), which was tied by `Jrev`, `Jswap`, and `0.98×` uniform scaling (`3/3` rings); `0` new hard-target paths even in post-hoc `Best_of_Pool`; empirical false self-closure documented (`8F0N_A` slot 1 closed a 7-gate-safe non-reference ring `[17,21,26,31]`, `P(wrong | self_close >= 1 ring) = 4/5` in `P6+2`).
6. **Tail Polish (`HpolishV2`, Wave 1B–5A Deduplicated)**:
   - `624 / 632 (98.73%)` trajectories pass all 7 hard geometry gates (`396/397` W1B–3 + `74/76` W4A + `154/159` W5A), documenting **8 counterexamples** (1 `C1'` chirality flip on `8TNS` slot 8 + 7 `bad_end == 0` residual heavy-atom clashes up to `0.656 Å` / Probe `249.7` on `8F0N_A W1`).
