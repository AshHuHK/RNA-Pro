# Campaign 3: `hpolish_rna` (`HpolishV4-RidingH`) Production Package & FoldBench End-to-End Validation (`§57–§63`, 2027-01-01)

- **Standalone Installable Package**: [`../hpolish_rna/`](../hpolish_rna/README.md) (`pip install --no-deps ./hpolish_rna`)
- **Full Release Report**: [`reports/CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md`](reports/CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md)
- **Live Campaign Board**: [`BOARD.md`](BOARD.md) · **Full Trio Audit Log (§1–§63)**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **Production Verdict**: **`CONDITIONAL PASS`** (`5,821` files SHA-256 verified across 5 archives; zero upstream Protenix edits; strict `2021-09-30`-cutoff alignment; zero sealed data touched).

## Summary
- **CLI `.cif → .cif` Production Pipeline (`PASS`)**: `216/216` CLI runs across `54` raw official `protenix-v2` & `v1-default` FoldBench `.cif` exports (`0` errors, bit-exact repeat, `302,148` non-coordinate lines preserved, `90,024` frozen protein atom rows `0.0 Å` drift, `4.2–4.7 s/structure` single-threaded CPU).
- **`HpolishV4-RidingH` First-Principles Explicit Riding-H Physics (`PASS` on RNA Monomer / RNA–Ligand / Non-G4 RNA–Ion Safety & Group Probe)**: Single frozen physics recipe locked ONLY on W0 (`48` poses, zero re-tuning) achieved **`RNA Reduce/Probe <= raw`** across all **11/11** dev/blind/FoldBench strata while preserving 100% of existing `<2 Å` valid Top-1 poses (`3/3` vs raw, `8/8` vs `V3.1`) and fixing Campaign 1's `6XJQ_A K2` counterexample (`14/37 → 0/0`).
- **Protein–RNA RNP & Honest Scope (`CONDITIONAL`)**: Primary FoldBench RNP Top-1 safety `0→5/5` (`v2`, `14/15` all-seed, Probe `33→18`) and `0→2/5` (`v1-default`, `12/15` all-seed, Probe `78→65`), with `ΔInterface lDDT15 = -0.000135 / -0.000025` and unchanged `Fnat`. Always deliver `.cif` alongside `receipt.json` (rolled-back items explicitly flagged; default `--mode v4_allh --device cpu --pb off --probe off`; does not claim per-case zero Probe increase, docking accuracy gain, or replacement of legacy G4 `HpolishV2`).
