# Phase 5 Card #3 Stage-1 Blind Closure Report Errata v1.1

> **Governing Status**: Companion errata to `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md` (`3fc70c08b49f9db675dc54ced50957e96d4294697b0de62ad882a3a2762f4a3f`, preserved unmodified at `0444`). Must be cited together with v1.
> **Closure Verdict Unchanged**: Phase 5 Card #3 Stage-1 remains formally **CLOSED (`STOP_AT_BLIND_DIAGNOSTIC`)**, confirmed by AGY (§133) and Codex #1 (§134 `CONVERGED`, §136 maintained). None of the corrections below alter any technical gate (`R1/R2/R3 = PASS`), any functional gate (`True, True, False, False`), or the `STOP_AT_BLIND_DIAGNOSTIC` verdict.

---

## Errata Items (Addressing Codex #1 §136.1)

1. **Huber Loss Units (`v1` Section 3.1 Table Header & Section 3.2)**:
   - Because `CopySymmetricDistancePotential` uses Huber excess $0.5 \cdot e^2$ for $e \le \delta$ and $\delta (e - 0.5\delta)$ for $e > \delta$ (divided by denominator `5`, with $\delta = 1.0\ \text{Å}$), the three loss columns (`Primary (CA,C1') mean20`, `rep_atom mean20`, `heavy_min mean20`) carry units of **`Å²`**, NOT `Å`. Distances (`d`, `upper_A`) and Kabsch RMSDs carry units of **`Å`**.
2. **`C` vs `W` Positive Drop Sign (`v1` Section 3.1 Table Row `W`)**:
   - Under the positive-drop convention `(ref - C) / ref`, `C` relative to `W` (`(44.04812 - 36.31999) / 44.04812`) is **`+17.54%`** (was printed with a minus sign `-17.54%` while `C vs B` used `+20.33987%`).
3. **`W_A` and `W_B` Raw `pr_lt15_total` Means (`v1` Section 3.1 Table Row `W`)**:
   - Directly verified from `stage1_9N9C_u_boltz2_blind_lock.json` (`3339f7db`) and Codex #1 `p5_c3_slots134.txt`:
     - `W_A` `pr_lt15` `added / total` = **`8.45 / 8.50`** (corrects typographical `8.45 / 8.55` in `v1`).
     - `W_B` `pr_lt15` `added / total` = **`8.95 / 9.25`** (corrects typographical `8.95 / 9.05` in `v1`).
   - All other `pr_lt15` values (`U: 0.00/9.20`, `B: 3.80/8.60`, `C_A: 9.25/9.40`, `C_B: 8.95/8.95`) remain exact.
4. **Precision of Audit & File-Integrity Wording (`v1` Sections 1 & 2)**:
   - **"Unmodified" scope (`v1` L14)**: Applies specifically to the 4 frozen files inside `stage1_9N9C_u_boltz2_blind_locked_v1/` (`229e7223`, `3339f7db`, `eba29164`, `d5a4abda`) and prior frozen Stage-1 protocol/runner/smoke assets, while explicitly preserving the Section 1 external wall-clock disclosure that `stage1_9N9C_u_boltz2_v1_external_wallclock.log` (`ab2f2083`) was overwritten by the read-only watcher (`task-3726`).
   - **R2 `.pt` identity (`v1` L41)**: Byte-for-byte identity holds between the corresponding `[5, 8032, 3]` FP32 coordinate tensors inside `r2_repeat_excluded_coords.pt` (`d5a4abda`) and `stage1_9N9C_u_boltz2_raw_coords.pt` (`eba29164["pkt_01__C_A"]`); the two `.pt` container files themselves have distinct file SHA-256 digests.
   - **§134 verification scope (`v1` L38–43)**: Codex #1 §134 independently verified the stored topology records/digests/signatures inside `3339f7db`, regenerated the 6-tensor CPU tape and 19 dense conditioning matrices, recomputed all 240 global valid-atom Kabsch RMSDs directly from `eba29164`, and re-aggregated all stored **per-slot summary** losses and close-contact counts. Because `3339f7db` stores per-slot summaries rather than per-restraint-pair losses or full atom-pair close-contact set members, §134 did not reconstruct those fine-grained members from raw coordinates; independent coordinate-level recomputation of those quantities is deferred to Stage-1B.
