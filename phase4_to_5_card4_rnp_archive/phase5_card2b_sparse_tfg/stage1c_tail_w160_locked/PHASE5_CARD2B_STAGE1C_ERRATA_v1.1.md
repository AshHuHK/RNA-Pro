# Phase 5 Card #2B Stage-1c Report Errata v1.1 (Codex #1 §93 & Codex #2 §83 Closeout)

- **Original Report Preserved Unmodified**: `stage1c_tail_w160_locked/PHASE5_CARD2B_STAGE1C_REPORT.md` (`0444`, SHA-256 `86d492e14007660d81c3f8d015b43a468a5cf26f394a81bc3cba477a8f1b7cc2`) is retained strictly unmodified.
- **Canonical Reference Report**: `stage1c_tail_w160_locked/stage1c_eval_report.json` (`0444`, SHA-256 `708b9793d07726c94535aab2ad3d6e2a0beacfafba913db2ac13e59f47dd56df`).
- **Original Blind Audit Preserved Unmodified**: `stage1c_tail_w160_locked/pre_eval_stage1c_audit_nobody.json` (`0444`, SHA-256 `8ef0f1b049b12de3be02697ec9997abe2939fbac38442a23455d49798a2c1261`, `PRE_EVAL_STAGE1C_AUDIT_PASS: false`) stands independently; `stage1c_eval_report.json`'s `pre_eval_pass: true` does NOT replace or override `8ef0f1b0`.

## Corrections & Clarifications

### 1. Typographical & Summary-Label Corrections (L9, L48, L52–53, L121, L126)
1. **L52 `Base_U` Fixed-Top1 Restraint Satisfaction Count**: Written as `2/40`; **corrected to `6/40`** (per-cell values in report order: `1, 1, 1, 1, 0, 1, 0, 1`, matching `708b9793` and `85be3acd`; triplet `[>=4/5, <4/5, und] = [0, 8, 0]` is unchanged).
2. **L121 & L126 `Base_U` Huber Loss Rounding & Arm Scope**: `Base_U` Clean Huber loss on `9N9C u P2 s3` is `15.48497`, which rounds to **`15.48`** (not `15.49`). In L126 (`PermNull` row), the `Base_U` column reports `Base_U` evaluated on the **Clean** packet (`Base_U` has no PermNull packet).
3. **L9 & L53 Percentage Pairs**: `-41.81% / -44.46%` (Clean) and `-52.57% / -52.74%` (PermNull) denote **Fixed-Top1 (8 cells) / All-5 (40 samples) mean (equivalently total-sum) RelV2 own-packet Huber loss percentage change** from `Orig_90_120` to `Ext_90_160`.
4. **§82 Summary Net Reversion Range**: The range `99.93%–100.05%` in §82 covered only the two Clean columns (`99.932%, 100.053%`); across all four columns (`Clean fixed / Clean S5 / PermNull fixed / PermNull S5`), `Orig` `(b159 - post120) / (raw199 - post120)` spans **`99.416%–100.053%`** (`99.932%, 100.053%, 99.416%, 99.800%`).

### 2. Native Protein-RNA (`PR`) Interface DockQ Direction, FP Surge, DiD Nuances & Single-Slot Sensitivity (L9, L60–86)
1. **L9 DockQ Direction & Metric Scope**: Replace `"FAILED to improve unrestrained interface recovery or global DockQ"` with:
   > Native protein-RNA (`PR`) interface DockQ showed a small average uptick (`Clean_ext - Clean_orig`: Fixed `+0.0001381` [`6/8` up], All-5 `+0.0013631` [`28/40` up], max `0.05782`), while primary unrestrained `pm2` Fnat declined (`Fixed -3/500`, `0` win / `6` tie / `2` loss; `All-5 -519/115000`, `4` win / `27` tie / `9` loss [`9N9C +0.000974`, `8CBO -0.01000`]), unrestrained `FP` rose (`Fixed 888 -> 1009` [`8/8` up]; `All-5 4857 -> 5240` [`31` up / `1` tie / `8` down]), and `0/40` samples passed exploratory `v1` or `v2` — no consistent improvement or new passing structure was observed.
   - Note: Reported DockQ is the native protein-RNA (`PR`) interface DockQ (`pr_dockq`), NOT whole-assembly DockQ.
2. **All-5 `DiD` Decomposition & Single-Slot Sensitivity (L85)**:
   - The `both-arms-declined` note in L85 applies strictly to `pm2` (`+1663/230000`) and `precision` (`+0.00367`). In contrast, All-5 `PR DockQ` `DiD` (`+0.00200`) equals Clean `+0.00136` minus PermNull `-0.00064`.
   - **Single-Slot Leverage on S5 `pm2` DiD**: Slot `8CBO v P1 s0` (`Clean 10/25 -> 9/25`, `PermNull 10/25 -> 2/25`, identical chain maps; Clean has `6` `clashes_lt15`) alone contributes `+(7/25)/40 = +0.00700`, accounting for **`96.81%`** of the net S5 `pm2` DiD (`+1663/230000 = +0.0072304`). Retaining the full `40`-pair denominator, positive S5 `pm2` DiD cannot be interpreted as specific benefit.
3. **Fixed-Top1 `DiD` Scope (L67)**: `"all negative"` applies only to the listed `pm2` (`-1/1000`), `PR DockQ` (`-0.00039`), and `precision` (`-0.00268`) endpoints. On secondary masks, Fixed-Top1 `DiD` is `+0.004747` on `pm4` (`-0.010724 - (-0.015471)`) and `-0.008055` on `sp8` (`-0.009925 - (-0.001870)`).

### 3. Geometry Scope, Per-Arm Defect Separation & Precision Undefined Definition (L11, L93–94, L129–130)
1. **L11 Prior Zero-Defect Scope**: Prior zero covalent breaks and zero ring piercings apply strictly to the **matched Stage-1 `W_early` and Stage-1b `W_early_f003` columns** (other exploratory modes in Stage-1 Report §3.3 already exhibited breaks and ring piercings).
2. **L129–130 Per-Arm Defect Separation & Non-Localization**: Do NOT merge defects across arms. In Stage-1c `Ext_90_160_RelV2`:
   - **Clean (`n=40`)**: `1` sample with `2` peptide `C-N` breaks (`9N9C u P1 s1`); `1` sample with `2` ring piercings (`9N9C v P1 s1`, fixed-Top1).
   - **PermNull (`n=40`)**: `0` covalent breaks; `1` sample with `1` ring piercing (`8CBO v P2 s4`).
   - Final-structure endpoint evaluation cannot distinguish whether a given defect arose during guided denoising (`122..160`) or during `RelV2` post-processing.
3. **L130 `9N9C u P2 s3` Close Contacts**: While `9N9C u P2 s3` (`L = 0.00463`, `Q = 0.02731`) had `0` covalent breaks, `0` chiral flips, `0` ring piercings, and `0` `clashes_lt15`, it still carried **`newSN_vsBase = 2`** (not zero close-contact cost).
4. **L93–94 Interface-Level Precision Undefined Definition**: Interface-level unrestrained precision is undefined whenever the **predicted contact denominator `TP + FP == 0`** (`4/20` per arm in Fixed-Top1; `18, 19, 20, 17, 17` out of `100` across the 5 All-5 arms). On `kept == 0` subsets, `TP == 0` automatically, so `TP + FP == 0` coincides with `FP == 0`, which is NOT a general `FP == 0` rule.

### 4. Strict Observational & Causal Attribution Boundary (L53, L129–130)
- Remove over-strong causal phrasing (`"proves"`, `"mechanistic closure"`, `"frozen z_trunk lock-in"`, `"only local bending"`) in L53 and L129–130.
- **Corrected Conclusion Statement**:
  > Under this non-equal-cost diffusion-VJP recipe on the two already-exposed dev targets (`9N9C`, `8CBO`), driving down own-packet loss (including to `L = 0.00463` on `9N9C u P2 s3`) did not produce consistent unrestrained interface recovery or any `v1`/`v2` passing structure, while increasing unrestrained false contacts, `<1.5 Å` close contacts, and introducing covalent `C-N` breaks (Clean: 1 sample, 2 breaks) and ring piercings (Clean: 1 sample, 2 rings; PermNull: 1 sample, 1 ring). Without a controlled trunk intervention, these exploratory observations do not uniquely adjudicate between competing causal bottlenecks (`H-Trunk` vs `H-Info` vs other mechanisms). Permanently stopping further amplification or window extension of this diffusion-VJP recipe is recorded as a **project-level stopping decision**. Stage-1 FAIL (`0d80ced6`) remains unmodified; Stage-2 and sealed `late` (`>= 2025-07-01`) remain strictly closed.
