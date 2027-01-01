# RNA–Small-Molecule Ligand & RNA–Ion × RFM / TFG / HpolishV3 (Campaign 2, 2027-01-01)

Full overnight autonomous 3-agent (`agy_lead` × `codex_a` × `codex_b`) empirical investigation of whether our own `RFMcoFold` (2D `cWW + NC17/LW18`), diffusion-time Training-Free Guidance (`TFG`), zero-label reranking (`Route B`), and target-blind all-atom physical safety polish (`HpolishV3`) improve official `2021-09-30`-cutoff **Protenix** (`protenix-v2` and `protenix_base_default_v1.0.0`) on **RNA–Small-Molecule Ligand** and **Non-G4 RNA–Ion** 3D complex prediction across 4 Post-`2021-09-30` datasets (`20` targets, `17` SHA-256 audited archives, `59,000+` zero-discrepancy cross-checked fields).

## Quick Links
- **Full Overnight Final Report (Chinese + Complete Tables)**: [`reports/OVERNIGHT_RNA_LIGAND_ION_RFM_TFG_REPORT_20270101.md`](reports/OVERNIGHT_RNA_LIGAND_ION_RFM_TFG_REPORT_20270101.md)
- **Live Campaign Board**: [`BOARD.md`](BOARD.md)
- **Full Verbatim Trio Audit Log (§1–§56)**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **Core Code**:
  - Target-blind all-atom RNA+Ligand safety polish: [`exp/lig_w1_d4_tfg/hpolish_v3.py`](exp/lig_w1_d4_tfg/hpolish_v3.py) & multi-entity / RNA-only [`exp/lig_w3_xray_v2/hpolish_v3_1.py`](exp/lig_w3_xray_v2/hpolish_v3_1.py)
  - Independent PoseBusters 0.7.1 + 4-ribose-chirality + symmetry-corrected fixed-frame evaluator: [`audits/lig_w0_triage/lig_eval_core.py`](audits/lig_w0_triage/lig_eval_core.py)
  - Zero-leak from-scratch pre-2021 `RFM-PurePre21` training/eval code: [`exp/lig_w1_rfm_pure21/src/`](exp/lig_w1_rfm_pure21/src/)

## Key Findings (Zero Exaggeration, Strictly `2021-09-30`-Cutoff Aligned)
1. **Verified Positive (`HpolishV3`, Target-Blind Heavy-Atom + PoseBusters Safety Polish)**:
   - Official Protenix `has_clash` reported `0/96` clashes on Wave 0 while independent all-atom + PoseBusters 0.7.1 auditing detected `59/96` colliding structures (`18/32` geometric `<2 Å` poses failed safety).
   - Across `16` RNA–Ligand families (`W0 8 X-ray monomers` + `Confirm-4 NMR/Cryo-EM` + `X-Ray-4 multi-chain/multi-copy assemblies`), `HpolishV3.1` lifted Top-1 full heavy-atom + PoseBusters 0.7.1 + 4-ribose-chirality safety from **`2/16 → 16/16 (100%)`** on `protenix-v2` and **`2/16 → 14/16 (87.5%)`** on `v1-default`, rescuing **`100% (4/4)`** of geometrically `<2.0 Å` Top-1 predictions on BOTH hosts (`v2: 1/16 → 4/16`, `v1-default: 2/16 → 4/16`, `ΔlDDT-PLI = -0.0003 .. -0.0020`), and lifted Non-G4 RNA–Ion `D2` safety from **`9/18 → 18/18`**.
   - *Honest caveats*: Repairs heavy-atom & PoseBusters safety ONLY (does not turn `>2 Å` wrong poses into `<2 Å`; `7EDL` has 4 identical pre-2021 sequences); `V3.1`'s `ProbeSafe` claim is **KILLED** because RNA-only Reduce/Probe counts remained above raw across all 6 Top-1 strata.
2. **Decisively Falsified / KILLED**:
   - **Blind Zero-Leak `RFM-PurePre21 + TFG`** (dose-equalized `[0.99999996, 1.00000003]`): `1/4` valid Top-1 across all 4 arms, lost on `ΔPLI` to both `J_2D_shuf (-0.0037)` and `NonSpec_Compress (-0.0075)`, degraded `9BZC` full-chain C1' by `+2.68 Å`.
   - **Oracle `cWW+NC17` 2D-TFG (Late `94..159` AND Early+Mid `20..159`) & Oracle Pocket-Footprint TFG**: `0/9` (late) and `0/6` (early) `<2.0 Å` hits; only `8KHH` showed partial pocket scaffolding (`4.83 → 2.85 Å, PLI +0.128`).
   - **`K=3` Native Reranking (`Route B`)**, **Fixed `2×Mg²⁺` Co-Folding** (RNA–Ligand & Non-G4 RNA–Ion `D2`, safe ion placement F1 = `0.000`), and legacy `NC_v2`/`HetFusion_v3`/`ts14k` weights (excluded for post-2021 training/auxiliary date contamination).
