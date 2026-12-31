# RFMcoFold × Protenix × RNA G4 Campaign (`2026-12-31`, Final §40)

Complete reproducible code, independent red-team audit tables, SHA-256 verification manifests, errata/scope notes, and final technical report for the **RFMcoFold × Protenix × RNA G-Quadruplex (G4)** autonomous dual-H800 campaign (`Phase 0 → Wave 1 → Wave 2 → Wave 3 → Wave 4A → Wave 5A → Wave 6A/6B`, `CONVERGED` at §40).

## Quick Navigation
- **Final Technical Report (Phase 0 → Wave 6B)**: [`FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md`](FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md)
- **Live Campaign Board (Final Snapshot)**: [`BOARD.md`](BOARD.md)
- **Full 40-Section 3-Agent Decision & Audit Log**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **Wave 6A 3-Generation Matrix (`v0.5 vs v1-default vs v2`)**: [`audits/b36_w6a_audit/MATRIX.md`](audits/b36_w6a_audit/MATRIX.md)
- **Wave 6B 3-Fresh-Seed Confirmation (`v1-default K2`)**: [`audits/b39_w6b_audit/CONFIRM.md`](audits/b39_w6b_audit/CONFIRM.md)
- **Independent §19 Errata & §26 Scope Note**: [`audits/codex_b_report_check/ERRATA.md`](audits/codex_b_report_check/ERRATA.md), [`audits/codex_b_report_check26/NOTE.md`](audits/codex_b_report_check26/NOTE.md)

## Headline Verified Outcomes (All Hosts Share wwPDB Cutoff `2021-09-30`; `v1-2506` Never Used on `Post21`)
1. **🏆 `protenix_base_default_v1.0.0` + `2× K⁺` (Zero TFG, Zero 2D Graph, `HpolishV2`) — 5/5 Seeds Replicated**:
   - Across **3 completely independent confirmation seeds (`20261240..42`, `36/36` 7-gate-safe)**, every single seed hit **`17/30` primary safe rings (`51/90`), `19/34` extended rings (`57/102`), `6/12` complete safe paths (`18/36`), `clean18 4/7` (`10/18` rings/seed), mean core `3.945 Å`, Probe `3.19`** (identical `6` solved targets across all `5/5` discovery + confirmation seeds: `7Q48 [0.74 Å], 7Q6L [0.97 Å], 7SXP [1.09 Å], 8FYH, 8U5J_A, 8U5R_A [0.77 Å]`).
   - vs `v1-default RNA`: core **`-3.98 Å`** (11/12 targets, 7/8 families improved; equal-family path rate `10.42% → 45.83%`); vs `v1-default LI2`: core **`-2.86 Å`** (9/12 targets, 6/8 families improved; extra `+2` paths vs `LI2` come exclusively from BCL2 `7Q48/7Q6L` where all 12 `RNA/LI2` controls get `0` rings even under arbitrary positive scaling).
   - **Honest Boundaries**: `raw` had `8/36` safe paths (all 18 geometric paths present in `raw`, `HpolishV2` rescued 10 to 7-gate-safe); 13 curated non-G4s had **`0/13` false G4 rings/paths**, **but overall guardrail KILLED** due to `6XJQ_A K2` residual clashes (`25/26` 7-gate) and Post21 `8K30_A` C1' RMSD degradation (`10.90 → 17.68 Å`, `+6.79 Å`).
2. **`protenix-v2` (464M, `c_z=256`, Cutoff `2021-09-30`)**:
   - Strongest pure-RNA host (`12/30·3/12` and `10/30·3/12`, `cWW 37/51`), `0/3` false G4s on Post21 non-G4s, **but weak `K⁺` response** (`11/30·4/12`, core `6.19/6.18 Å`; BCL2 worse than `v0.5 K2` by `4.6–5.0 Å`).
3. **`v0.5.0` + `2× K⁺` + Wave 3 Non-G4 Guardrail — PASS (Most Conservative Zero-Degradation Mode)**:
   - Core `6.71→5.23 Å` (`20261231`) & `7.10→5.33 Å` (`20261239`), `26/26` 7-gate-safe, `0/13` false G4 paths, zero systematic fold degradation on all 13 curated non-G4s.
4. **Oracle TFG (`K2 + CoordTwoStage`) & Blind Inference-Time TFG**:
   - `v0.5.0` Oracle PASS on unseen seeds for `7Q48` (`3/5`, `1.234 Å`, Holm `p=0.0625`) and `8U5R_A` (`2/3`, `2.673 Å`); KILL on `v0.5.0` `8Q4O` (`0/3`) and `v1-default` `8EYU_A / 8F0N_A` (`0/3`, plus `G20 C4'` chirality inversion caught on `8F0N_A Jrev`).
   - All blind inference-time TFG routes (Wave 2A OOF 2D→3D, Wave 4A dynamic unordered sets, Wave 5A static `P6/P6+2` + 3D self-consistency) KILLED, documenting empirical 7-gate-safe false self-closure (`8F0N_A` slot 1).
