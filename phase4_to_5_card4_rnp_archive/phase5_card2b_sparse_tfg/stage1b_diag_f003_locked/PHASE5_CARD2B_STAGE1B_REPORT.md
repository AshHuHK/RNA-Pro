# Phase 5 Card #2B Stage-1b — Exploratory Single-Variable Amplitude Diagnostic Report (`f = 0.003` vs `0.01`)

> **Strict Evidentiary Label (Pre-Lock v2 `9863b7da` · Codex #1 §83 · Codex #2 §78)**:
> *Exploratory Single-Variable Amplitude Diagnostic (`Attempt #1` / `Stage-1b`, `VJP_RMS_FLOOR = 0.003` vs `0.01`) on Two Already-Exposed Dev Targets (`9N9C`, `8CBO`), Selected Post-Unblinding from the Three Exposed Stage-1 Targets (`9N9C`, `8ZQ9`, `8CBO`). NOT Confirmatory Validation, NOT Independent Generalization Evidence, NOT Real Wet-Lab Validation. Original Stage-1 Failure (`gate_passed = False`, `stage1_eval_report.json` `0d80ced6...`, Report `77a0610a` + Errata v1.1 `22a91611` + Addendum v1.2 `32d4be92`) Stands Permanently Unmodified. `8ZQ9` Was Not Referenced in Stage-1b. Stage-2 Prospective Targets and Sealed `late` (`>= 2025-07-01`) Remain Strictly Closed.*

---

## 1. Locked Artifact Manifest & Audit Provenance (All `0444`)

| Artifact | Path (relative to `phase5_card2b_sparse_tfg/`) | SHA-256 | Role |
|---|---|---|---|
| Pre-Lock v2 | `PHASE5_CARD2B_STAGE1B_DIAG_PRELOCK_v2.md` | `9863b7dae82dfc45ffa7edd89af2f9043b0fb61a06a4e752671d70e5c0527bdf` | Exploratory pre-lock |
| Runner | `run_phase5_card2b_stage1b_diag.py` | `4f0c8f67f3c019a48c832cfd15341203af223e4763b3dd388e45d818bb907aa2` | Locked `nobody` GPU runner |
| Blind Lock | `stage1b_diag_f003_locked/stage1b_diag_blind_lock.json` | `53320ce1ff87696c91d312e746f5b9751e1592357105d62ff85220ce913db025` | GPU blind lock (`uid=65534`) |
| GPU Wallclock | `stage1b_diag_f003_locked/external_wallclock.log` | `3a2747630c979ae3e94081b9cf635b77dcfd76f0a2b0762ddb575cfffdc833e9` | `NOBODY_RC=0`, `6,268.95 s` (`9N9C=1,751.39 s`, `8CBO=4,445.18 s`) |
| Pre-Eval Audit | `stage1b_diag_f003_locked/pre_eval_traj_audit_nobody.json` | `26b299f187318851f2937f645fc0a780876a0bf0ec7092a6203fd7a593cbb0a6` | `PRE_EVAL_AUDIT_PASS=true` (`256` batch / `1,280` sample steps) |
| Eval Adapter | `eval_phase5_card2b_stage1b_diag.py` | `37aec33740161bcf4b2b8d619b75b3f8d8589fe96d564039cfdea5383a5ad32e` | 2-target adapter reusing frozen v5 (`8965fba9`) |
| Eval Report | `stage1b_diag_f003_locked/stage1b_eval_report.json` | `85be3acd7a65f9b6196b5aef92270e72c7460ba5aeeba136a6f54f8578ec259f` | Single locked root exploratory eval |
| Eval Wallclock | `stage1b_diag_f003_locked/eval_root_wallclock.log` | `6856cf63a515e429aed93e318ae5635add1610a6c4154d1aa12094e03966678e` | `EVAL1B_RC=0`, `481.29 s` (`eval_wall_s=478.24 s`) |

- **Exact Bit-for-Bit Reproduction & Integrity**: All `4` sets (`9N9C u/v`, `8CBO u/v`) reproduced Stage-1 `Base_U_raw` via `torch.equal` (`max_diff = 0.0`), `TFG_Zero = 0.0`, non-empty `msa_tape_sha` (`9N9C: 680473ad...`, `8CBO: 2291a4c9...`). Across `1,280` sample-steps: `1,279` updated, `1` already-satisfied no-op (`L = 0.0`), `0` fallback, `0` bad grad, `0` non-finite, `max|y-b| = 0.0`, peak atom-cap ratio `0.372795` vs true cap `2.5 · t_hat`.
- **Scoring Scope & Overlap Regression vs Frozen Stage-1 (`0d80ced6`)**:
  - `160` expanded arm×packet×sample rows map to **`140` unique scored structures** (`80` new `f=0.003` + `20` recomputed Stage-1 `Base_U` [reused across `P1/P2` as 8 fixed / 40 all-5 rows] + `40` recomputed Stage-1 `Clean(0.01)`), with **zero fixed-Top1 backfill for non-fixed indices** and `140/140` valid complete within-entity DockQ BA1 chain maps.
  - Program-level overlap regression (`verify_overlap_regression_vs_stage1_report`): `80/80` DockQ checks (covering `60` unique old structures, `max_abs_diff = 0.0`), `240/240` exact checks (`208` Fnat fractions + `32` Base fixed risk digests), `312/312` geometry fields & `v1/v2` flags — `0` mismatches.
  - Post-eval deep overlap audit: `32/32` chain maps, `32/32` `pr_interfaces`, `32/32` `dockq_3terms` (3-term sum max residual `8.81e-8`), `128/128` Clean `.01` & Base risk digests across all 4 masks, `320/320` per-interface raw `(total_native, kept_denominator, recovered, false_contacts, fnat_exact, kept_nat_digest)` — `0` mismatches. (Codex #2 §78 independently confirmed `80` Q, `80` primary F, `96` visible summaries, `240` shared sub-entries, `312` old-arm & `96` base shared geometry fields directly from `85be3acd` vs `0d80ced6`.)

---

## 2. Trajectory Dynamics & Manipulation Check (Pattern B — Immediate Drop + Partial Reversion)

- **Matched-Interval Step-to-Step Reversion (`i = 90, 92, ..., 118`; `D_i = pre_i - post_i`, `R_i = pre_{i+2} - post_i`, own-packet Huber loss)**:
  - `Clean fixed_top1` (`120` intervals): `mean_D = 6.0198`, `mean_R = 5.3398`, **`ΣR / ΣD = 88.70%`**, `57/118` improved steps reverted to `pre_{i+2} >= pre_i`.
  - `Clean all-5` (`600` intervals): `mean_D = 5.9227`, `mean_R = 5.0071`, **`ΣR / ΣD = 84.54%`**, `269/593`.
  - `PermNull fixed_top1` (`120` intervals): `mean_D = 7.1420`, `mean_R = 6.2208`, **`ΣR / ΣD = 87.10%`**, `47/119`.
  - `PermNull all-5` (`600` intervals): `mean_D = 7.0119`, `mean_R = 5.8373`, **`ΣR / ΣD = 83.25%`**, `264/596`.
- **Window-End & Post-Window Progression (Clean fixed-Top1 mean own-packet Huber loss)**:
  - `Base 63.01 -> f0.01 RelV2 52.70 -> f0.003 pre90 49.70 -> post120 34.72 -> raw199 44.02 (+9.30) -> RelV2 44.05 (+0.03)`.
  - `7/8` fixed-Top1 cells rose from `post120 -> raw199`, yet **`8/8` stayed below matched `Base_U` raw** (mean `-18.90`): *immediate improvement with partial reversion, retaining net final loss reduction vs Base, without attributing post-120 reversion causally to churn or trunk prior to interventional control*.
- **Manipulation Check (`<= 18.0 Å`, fixed-Top1 `(>=4/5, <4/5, undetermined)` summing strictly to `8`)**:
  - `Base_U (on Clean)`: `(0, 8, 0)`, `6/40` (S5: `24/200`); `Clean_f010 (on Clean)`: `(0, 8, 0)`, `7/40` (S5: `34/200`); **`Clean_f003 (on Clean)`: `(0, 8, 0)`, `7/40`** (S5: `48/200`, only `1/40` sample `9N9C u P1 s=4` reached `4/5`); `PermNull_f003 (on Own)`: `(0, 8, 0)`, `11/40` (S5: `41/200`); `PermNull_f003 (accidental on Clean)`: `(0, 8, 0)`, `6/40` (S5: `37/200`).

---

## 3. Exploratory Reference Outcomes (All 8 Fixed-Top1 Cells & All 40 Same-Index S5 Pairs)

> **Important Scope Notes**:
> 1. Native-contact PR interfaces evaluated: `9N9C` DockQ auth `['A:c', 'B:c']` (label `['A:C', 'B:C']`); `8CBO` DockQ auth `['C:T', 'D:T', 'E:T']` (label `['C:F', 'D:F', 'E:F']`). Precision and false-contact counts (`FP`) apply **strictly to these native-contact interfaces** and do NOT extrapolate to the full assembly.
> 2. **Pooled vs Interface-Level Missingness**: Pooled primary endpoints are `8/8` (fixed-Top1) and `40/40` (S5) complete with `0` pooled `precision == None`. At the **single-interface** level (`100` native interface records per arm across 40 sample slots), `±2` precision is undefined (`0` predicted unrestrained contacts on that interface) on `18 / 18 / 19 / 17` records for `Base_U / Clean_f010 / Clean_f003 / PermNull_f003`. Furthermore, `48` expanded sub-entries across the table have `kept_denominator == 0` (e.g. `8CBO C:F, D:F` on `P1` have `(0, 0, 25)` true contacts) while still contributing false positives to pooled precision; precision denominators must not be conflated with Fnat denominators.
> 3. **Non-Independence of Fixed-Top1 and All-5**: Fixed-Top1 (`8` cells) is embedded inside All-5 (`40` cells) and is **not** an independent replicate. Post-hoc decomposition of the remaining 4 non-fixed samples gives `Clean_f003` `±2` means of `-2779/368000` (vs Base), `-221/23000` (vs `f0.01`), and `-3949/368000` (vs PermNull).

### 3.1 Three Pre-Locked Contrasts — Fixed-Top1 (`8/8` Complete) & All-5 Same-Index (`40/40` Complete)

| Selector | Contrast | `Fnat ±2` (Exact) | `Fnat ±4` (Exact) | `Fnat Spatial 8Å` | `ΔDockQ` | `ΔPrec ±2` |
|---|---|---:|---:|---:|---:|---:|
| **Fixed-Top1** (`8/8`, `0/2` `uv+`) | `Clean_f003 - Base_U` | **`0.00000`** (`0/1`; `9N9C -1/100, 8CBO +1/100`) | `-0.01864` (`-53/2844`) | `-0.00761` (`-171/22468`) | `-0.00023` | `+0.00228` |
| **Fixed-Top1** (`8/8`, `0/2` `uv+`) | `Clean_f003 - Clean_f010` | `+0.01100` (`11/1000`) | `-0.01231` (`-35/2844`) | `+0.00360` (`17171/4763216`) | `+0.00056` | `+0.01217` |
| **Fixed-Top1** (`8/8`, `0/2` `uv+`) | `Clean_f003 - PermNull_f003` | `+0.01228` (`113/9200`) | `+0.00239` (`17/7110`) | `+0.02091` (`6/287`) | `+0.00357` | `+0.00712` |
| **All-5 S5** (`40/40`, `8/8` 5/5) | `Clean_f003 - Base_U` | `-0.00604` (`-2779/460000`; `9N9C +0.00592, 8CBO -0.01800`) | `-0.01850` (`-263/14220`) | `-0.01677` | `+0.00086` | `-0.00013` |
| **All-5 S5** (`40/40`, `8/8` 5/5) | `Clean_f003 - Clean_f010` | `-0.00549` (`-631/115000`; `9N9C +0.00503, 8CBO -0.01600`) | `-0.01620` (`-32/1975`) | `-0.01668` | `-0.00033` | `+0.00034` |
| **All-5 S5** (`40/40`, `8/8` 5/5) | `Clean_f003 - PermNull_f003` | `-0.00613` (`-2819/460000`; `9N9C -0.01426, 8CBO +0.00200`) | `-0.01068` (`-1519/142200`) | `+0.00300` | `+0.00059` | `-0.00238` |
| **Huber Top-1** (*Diag only*, `8/8`)* | `Clean_f003 - Base / f010 / Perm` | `-0.02828 / -0.02351 / -0.02628` | — | — | `-0.00107 / -0.00408 / -0.00411` | `-0.01152 / -0.00717 / -0.00867` |

*\*Diagnostic Huber Rerank vs `Base_U` compares reranked `Clean_f003` against fixed-Top1 `Base_U`.*

- **High-Leverage Sample Observation (Preserved in Full Denominator)**: `8CBO u P1 si=1` dropped from `9/25` (Base, `f0.01`, PermNull) to `2/25` under `Clean_f003`, contributing `-0.007` alone to every 40-pair S5 `±2` mean; `8CBO v P1` fixed-Top1 gained `+1/25` on `±2` while losing `-1/9` on `±4` and `-1/41` on `spatial 8 Å`. Across all 40 `Clean_f003` samples, maximum `DockQ` was `0.04210` (`9N9C u P1 s=3`), and the sole `4/5`-satisfied sample (`9N9C u P1 s=4`) scored `DockQ = 0.03363`, `pm2 = 2/92` (Base `0.01679`, `0/92`).

### 3.2 All 8 Fixed-Top1 Cells (Unreduced `rec / kept` Counts, DockQ & Native-Interface `FP_pm2`)

| Cell (fix) | `rec / kept` (`f003 / Base / f010 / Perm`) | `DockQ` (`f003 / Base / f010 / Perm`) | `FP_pm2` (`f003 / Base / f010 / Perm`) |
|---|---|---|---|
| `9N9C u P1 (2)` | `0/92` / `0/92` / `0/92` / `0/92` | `0.01613 / 0.01987 / 0.01988 / 0.01940` | `188 / 164 / 166 / 169` |
| `9N9C u P2 (2)` | `2/125` / `8/125` / `4/125` / `9/125` | `0.01334 / 0.01987 / 0.01598 / 0.01940` | `108 / 132 / 135 / 126` |
| `9N9C v P1 (1)` | `0/92` / `0/92` / `0/92` / `2/92` | `0.01553 / 0.02056 / 0.02258 / 0.01582` | `216 / 163 / 196 / 226` |
| `9N9C v P2 (1)` | `9/125` / `8/125` / `1/125` / `2/125` | `0.02353 / 0.02056 / 0.01413 / 0.01572` | `157 / 138 / 136 / 171` |
| `8CBO u P1 (4)` | `10/25` / `10/25` / `10/25` / `10/25` | `0.03234 / 0.03161 / 0.03170 / 0.03207` | `71 / 71 / 71 / 73` |
| `8CBO u P2 (4)` | `0/29` / `0/29` / `0/29` / `0/29` | `0.03351 / 0.03161 / 0.03166 / 0.01641` | `62 / 67 / 68 / 68` |
| `8CBO v P1 (1)` | `7/25` / `6/25` / `6/25` / `4/25` | `0.02867 / 0.02470 / 0.02576 / 0.01877` | `43 / 67 / 70 / 52` |
| `8CBO v P2 (1)` | `0/29` / `0/29` / `0/29` / `0/29` | `0.02858 / 0.02470 / 0.02544 / 0.02545` | `43 / 66 / 63 / 60` |

---

## 4. Full Geometry & Exploratory `v1/v2` Ledger (Explicit All-5 Close-Contact Burden)

| Arm | Scope | C–N / O3'–P Breaks | Prot / RNA Chiral Flips | Ring Piercings | `clash_gate_fail` (`<1.5Å` pairs) | `new_sn_vs_base_raw > 0` (cum. pairs) | `new_sn_vs_mode_raw > 0` (cum. pairs) | `v1 / v2` Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Base_U` | Fixed 8 (4 uniq) | `0 / 0` | `0 / 0` | `0` | `0` (`0`) | `0` (`0`) | **N/A** (0 defined) | `0 / 0` |
| `Base_U` | All-5 40 (20 uniq) | `0 / 0` | `0 / 0` | `0` | `2` (`4`; 1 uniq `8CBO u s=0`) | `2` (`2`) | **N/A** (0 defined) | `0 / 0` |
| `Clean_f010` | Fixed 8 | `0 / 0` | `0 / 0` | `0` | `0` (`0`) | `4` (`—`) | `0` (`0`) | `0 / 0` |
| `Clean_f010` | All-5 40 | `0 / 0` | `0 / 0` | `0` | `1` (`2`) | `14` (`30`) | `0` (`0`) | `0 / 0` |
| `Clean_f003` | Fixed 8 | `0 / 0` | `0 / 0` | `0` | `0` (`0`) | `4` (`—`) | `0` (`0`) | `0 / 0` |
| `Clean_f003` | All-5 40 | `0 / 0` | `0 / 0` | `0` | **`3` (`7`)** (`+3/-1` vs `.01`) | **`24` (`72`)** (`+13/-3`; `68` in raw, `4` post-RelV2) | `3` (`4`) | `0 / 0` |
| `PermNull_f003` | Fixed 8 | `0 / 0` | `0 / 0` | `0` | `0` (`0`) | `3` (`—`) | `0` (`0`) | `0 / 0` |
| `PermNull_f003` | All-5 40 | `0 / 0` | `0 / 0` | `0` | `1` (`1`) | **`23` (`64`)** | `2` (`2`) | `0 / 0` |

- **Critical Takeaway**: While covalent bonds, chirality, and ring piercings remained strictly `0` across all `80` new `f=0.003` structures, the full S5 pool revealed a **clear non-local close-contact cost** (`Clean .01 -> .003`: `14 -> 24/40` samples, `30 -> 72` pairs [68 already present in raw before `LocalRel v2`], `clash_gate_fail` `1 -> 3/40`; mirrored in `PermNull_f003`: `23/40`, `64` pairs) that was masked in fixed-Top1 (`4/8` vs `4/8`, `0` clash fail). This rules out lowering `rms_floor` any further.
- **Exploratory Closeout Verdict**: *No consistent positive gain across targets or sample indices was observed on these two already-exposed dev targets (mixed exploratory outcome; no equivalence test performed, so "true zero effect" is not claimed). Combined with the S5 close-contact burden and `0/8` fixed-Top1 `>=4/5` manipulation, further floor reduction in `W_early = 90..120` is closed.*
