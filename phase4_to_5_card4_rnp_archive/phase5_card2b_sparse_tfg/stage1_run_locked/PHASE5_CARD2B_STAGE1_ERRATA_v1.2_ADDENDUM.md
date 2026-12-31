# Phase 5 Card #2B Stage-1 — Standalone Errata Addendum (v1.2)

- **Original Locked Report (Preserved Untouched, `chmod 0444`)**: `PHASE5_CARD2B_STAGE1_REPORT.md` (`77a0610aa70d1ea86a63514e19ffa7e7d6b2e7f725c65ec66fc639eb1f16d157`)
- **Prior Errata v1.1 (Preserved Untouched, `chmod 0444`)**: `PHASE5_CARD2B_STAGE1_ERRATA_v1.1.md` (`22a9161180968db137a382778cc78458eeb8c5e567097d55cd55341cf47a6847`)
- **Primary Unblinded Report JSON (`chmod 0444`)**: `stage1_eval_report.json` (`0d80ced6a19f85e0d896c4cbb7d5fa7a906765d5c87b190bba4003a11f968aeb`)

This narrow addendum closes the final 3 numerical/wording clarifications noted by Codex #1 (§75) and Codex #2 (§73) on Errata v1.1, leaving the Stage-1 verdict (`gate_passed = False`, Stage-2 and `late` strictly deferred) unchanged:

1. **Per-Atom Cap Denominator Correction (`sparse_dist_ops.py:209–218`)**:
   - In frozen `sparse_dist_ops.py`, `0.08 · t_hat` is the global RMS trust-region budget, whereas the per-atom displacement cap is **`atom_cap_mult · t_hat = 2.5 · t_hat`** (NOT `2.5 · 0.08 · t_hat`).
   - Against the true cap `2.5 · t_hat` across all `5,120` sample-steps per window in Stage-1, max `applied_dx_peak / (2.5 · t_hat)` was **`0.331738`** (`W_early`) and **`0.574409`** (`W_mid`) — zero atom-cap hits (`0 / 5,120`).
2. **Exact Decomposition of `OverspendSens (S=10)` vs `EqualCost (S=5)` (`+857/31200`)**:
   - The shift from Contrast #5 (`W_early_Clean_Huber_vs_Rerank_EqualCost`, `-6103/10074000`) to Contrast #6 (`W_early_Clean_Huber_vs_Rerank_OverspendSens`, `+2345279/87308000 = +0.026862`) comes from **unguided-pool Huber rerank `S=5 -> S=10`** across **two** cells (not one):
     - `8CBO v:P1`: unguided Huber rerank dropped from `8/25` (`S=5`; note fixed `Base_U` was `6/25`) to `0/25` (`S=10`), contributing `(8/25)/12 = +2/75` (`~97.1%` of the macro shift);
     - `8ZQ9 u:P1`: unguided Huber rerank dropped from `1/104` (`S=5`) to `0/104` (`S=10`), contributing `(1/104)/12 = +1/1248` (`~2.9%` of the macro shift).
   - Exact identity: `-6103/10074000 + (8/25 + 1/104)/12 = -6103/10074000 + 857/31200 = +2345279/87308000 = +0.02686213...`.
3. **13-Contrast Completeness Wording Clarification**:
   - Errata v1.1's summary line should be read strictly as: the single overall Stage-1 Dev Gate failed (`gate_passed = False`); all 13 pre-locked contrast tables are complete (`12/12` cells each), of which 5 participate in the primary gate (NOT 13 independent gate failures).
