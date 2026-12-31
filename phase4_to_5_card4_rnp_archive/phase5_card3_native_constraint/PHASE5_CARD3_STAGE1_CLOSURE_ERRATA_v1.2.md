# Phase 5 Card #3 Stage-1 Blind Closure Report Errata v1.2

> **Governing Status**: Companion errata to `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md` (`3fc70c08b49f9db675dc54ced50957e96d4294697b0de62ad882a3a2762f4a3f`, `0444`) and `PHASE5_CARD3_STAGE1_CLOSURE_ERRATA_v1.1.md` (`0df269db5c67d2e1c2db41aa491d497399109869a47aeb8634a96e93818c4e72`, `0444`), both preserved unmodified. Must be cited together with v1 and v1.1.
> **Closure Verdict Unchanged**: Phase 5 Card #3 Stage-1 remains formally **CLOSED (`STOP_AT_BLIND_DIAGNOSTIC`)**, confirmed by AGY (§133) and Codex #1 (§134 `CONVERGED`, §136 & §138 maintained).

---

## Errata Item (Addressing Codex #1 §138)

1. **Huber Transition Parameter $\delta$ (`Errata v1.1` L11 Correction)**:
   - `Errata v1.1` Item 1 stated $\delta = 1.0\ \text{Å}$ in error. In the frozen governing Stage-1 v2 executor `run_phase5_card3_stage1_boltz2_contact_cond_v2.py` (`2bc4a130...`, lines 191, 2221, 2282) and Pre-Lock v2 (`4b822597...`), the exact Huber potential parameters are:
     - **`HUBER_DELTA_A = 4.0 Å`**,
     - **`D_UPPER_A = 18.0 Å`**,
     - **`DENOM_K = 5.0`**.
   - Specifically, for each restraint excess $e = \max(0, d - 18.0\ \text{Å})$, the per-restraint Huber term is $0.5\,e^2$ for $e \le 4.0\ \text{Å}$ and $4.0\,(e - 2.0)$ for $e > 4.0\ \text{Å}$, summed with weights (`1.0`) and divided by `5.0` (units: **`Å²`**). As an independent numerical check, 5 equal-weight restraints each exceeding `18.0 Å` by `6.0 Å` yield exactly $4.0 \times (6.0 - 2.0) = 16.0\ \text{Å}^2$.
   - All other items of `Errata v1.1` (loss units `Å²`, `C vs W = +17.54%`, `W_A = 8.45 / 8.50`, `W_B = 8.95 / 9.25`, timing disclosure, R2 tensor-content wording, and §134 audit scope) stand unchanged.
