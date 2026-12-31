# Phase 5 Card #2B Stage-1c Exploratory Report (`W_EXT = 90..160` Even vs Step-120 Fork Replay `90..120` Even, `f = 0.003`)

## 1. Strict Evidentiary Label, Scope & Archive Permanence
- **Evidentiary Label**: **Exploratory Attempt #2 (`Stage-1c`)** — Non-Equal-Cost Tail-Window Extension (`36` guided VJP steps `90..160` even vs `16`-step Step-120 fork replay `90..120` even, `rms_floor = 0.003`) on **two already-exposed Stage-1 dev targets (`9N9C`, `8CBO`)**.
  - **NOT confirmatory**; **NOT equal-cost timing isolation** (`+20` guided VJP steps / `+40` extra denoiser forwards per packet); **NOT independent generalization evidence**.
  - Original **Stage-1 FAIL (`gate_passed = False`)** (`stage1_eval_report.json` `0d80ced6...`, Report `77a0610a...` + Errata v1.1 `22a91611...` + Addendum v1.2 `32d4be92...`) and closed **Stage-1b** (`85be3acd...`, Report `49b533b8...` + Addendum v1.1 `52765a9c...`) stand **permanently unmodified**.
  - **Stage-2 prospective targets** and **sealed `late` (`>= 2025-07-01`)** remain **strictly closed and untouched**.
- **Headline Verdict — RETIRE THIS DIFFUSION-VJP RECIPE**:
  - Extending sparse-distance VJP across `122..160` (`+20` steps) lowered own-packet RelV2 Huber loss on `40/40` Clean (`-41.81% / -44.46%`) and `40/40` PermNull (`-52.57% / -52.74%`), **but FAILED to improve unrestrained interface recovery or global DockQ** (`Clean_ext vs Clean_orig`: Fixed-Top1 `pm2 = -3/500 [-0.00600]`, `dQ = +0.00014`; S5 `pm2 = -519/115000 [-0.00451]`, `dQ = +0.00136`; `0/2` `uv+`; `0/40` `joint_pass_v1`/`v2`; max Clean DockQ `0.05782` < `PermNull_orig` max `0.06606`).
  - Even when Clean samples achieved `>=4/5` restraint satisfaction and near-zero loss (`9N9C u P2 s3`: `L = 0.005`, `0` breaks/chiral/ring/clash15; `9N9C u P1 s4`: `L = 0.453`, `0 newSN`), **`DockQ` remained trapped at `0.02731` and `0.03480`** (unrestrained `pm2` `10/125 -> 9/125` and `2/92 -> 2/92`).
  - Meanwhile, pushing atom-level VJP into `122..160` (`t_hat -> 1.02 Å`) **broke Stage-1/1b's zero-covalent/zero-ring-piercing invariant**: Clean `Ext` introduced `2` peptide `C-N` breaks (`9N9C u P1 s1`) and `2` ring piercings (`9N9C v P1 s1`, fixed-Top1), PermNull `Ext` introduced `1` ring piercing (`8CBO v P2 s4`), and non-local `<1.5 Å` close contacts rose (`new-vs-Base_raw`: Clean `72 -> 77`, fixed `9 -> 21`; PermNull `64 -> 110`).
  - Per pre-lock and Codex #1 §89/§91 consensus, **further amplification or window extension of diffusion-time sparse-distance VJP on a frozen `z_trunk` is permanently retired**.

## 2. Frozen Provenance & Pre-Eval Audit Record (`0444`)
| Artifact | SHA-256 | Notes |
|---|---|---|
| `PHASE5_CARD2B_STAGE1C_TAILWINDOW_PRELOCK_v1.md` | `de220e0fb2f1752dec22f3736ded693773855741698e7b60fdcc3266d9876c50` | Codex #2 §80/§81 `CONVERGED` |
| `run_phase5_card2b_stage1c_tailwindow_v2.py` | `b44abf9b9fb26d9460b82760d6906fa7d3705f55f34d32fcdf77f622e0df8fa4` | `nobody` GPU runner (`@torch.no_grad()` + strict prefix) |
| `stage1c_tail_w160_locked/stage1c_tail_blind_lock.json` | `18692c4f5cfd7a36d01de7e0e160a2f908470385f29b4d6789923c8449c39f84` | `NOBODY_RC=0`, `NOBODY_EXT_S=7,832.80 s` (`9N9C=2,283.78 s`, `8CBO=5,520.27 s`) |
| `stage1c_tail_w160_locked/9N9C/9N9C_stage1c_lock.json` | `cf99e847b99d4227e5907fcc37dbeccd98673813204cfea9c5e18fa81bd7fbe4` | Per-target blind lock |
| `stage1c_tail_w160_locked/8CBO/8CBO_stage1c_lock.json` | `acfaf182a1f74c5a63ad970aee76205d898035c9aeef5e356a4e6b9810abe115` | Per-target blind lock |
| `stage1c_tail_w160_locked/external_wallclock.log` | `50d61a2a9aad901c6fa5ffee9aeccefcb6b12465f5e2f708b8f62e18eadcabc9` | `2026-12-29T02:31:27Z -> 04:42:00Z` |
| `stage1c_tail_w160_locked/pre_eval_stage1c_audit_nobody.json` | `8ef0f1b049b12de3be02697ec9997abe2939fbac38442a23455d49798a2c1261` | **Preserved unmodified (`PRE_EVAL_STAGE1C_AUDIT_PASS: false`)** |
| `stage1c_tail_w160_locked/pre_eval_stage1c_audit_addendum_nobody.json` | `94196cf232dd8181661e4ced147c59111fb257d41e0213778953eb30aaa34544` | CPU-vs-CPU (`320/320` `0.0`) vs cross-device split (`UID 65534`) |
| `eval_phase5_card2b_stage1c_tailwindow.py` | `123c77ae95c383629e3109c376f489ea2ad7f8b1df79b4966d1388724eea98cf` | Codex #1 §91 approved adapter |
| `cpu_smoke_eval_stage1c_tailwindow.json` | `c71074eeb7253ed7b0c2016ada2c21360fb44e7df402e0fa054c6d9685a9904e` | `UID 65534`, all synthetic + blind-input negative tests `PASS` |
| `pre_eval_stage1c_adapter_check_nobody.json` | `34660ca6203811ff718ce2624c1311e5dd01ad42edcb72d265783b5c9f8cc872` | `UID 65534`, `pre_eval_pass: true` |
| `stage1c_tail_w160_locked/stage1c_eval_report.json` | `708b9793d07726c94535aab2ad3d6e2a0beacfafba913db2ac13e59f47dd56df` | **`EVAL1C_RC=0`, `EVAL1C_EXT_S=277.15 s` (`eval_wall_s=274.01 s`)** |
| `stage1c_tail_w160_locked/eval_root.log` | `a2958cdd530f8f418d730abbf68c377f8b0c82262fb50a99794d9d37b0a5191b` | Root eval stdout/stderr |
| `stage1c_tail_w160_locked/eval_root_wallclock.log` | `becf5b93bc3d5edcf0a38663c7bc163404ab2b91a67e5ea45afa1612d89d1877` | `2026-12-29T05:03:33Z -> 05:08:11Z` |

- **Original Audit Addendum Summary (`8ef0f1b0` + `94196cf2`)**:
  - `8ef0f1b0` retains `PRE_EVAL_STAGE1C_AUDIT_PASS: false` because it asserted exact `0.0` equality between CPU FP32 recomputed `raw` loss and CUDA FP32 `step199 L_x_next`. No pre-locked threshold (`W_EXT TFG_Zero <= 1e-5`, prefix float comparator `<= 1e-5` with actual observed max `0.0` across `35,840` leaves) was altered or repurposed for cross-device comparison.
  - Split recomputation (`94196cf2`): **CPU-vs-CPU** (`Orig` & `Ext` `raw` + `RelV2`): `320/320` exact `0.0` loss diff, `0` sat mismatches; **Cross-device CUDA `step199` vs CPU `raw`**: `Ext` `36/80` nonzero, max `5.7220459e-6` (`3` FP32 ULPs); `Orig` `34/80` nonzero, `1 > 1e-5` (`8CBO v P2 Clean s1`: `1.1444092e-5`, `50.79129791` vs `50.79130936`, `3` FP32 ULPs, FP64 `50.79130210`); `160/160` sat counts exact.
- **Evaluation Scope & Missingness**:
  - `80/80` new `Ext_90_160_RelV2` structs scored (`0` non-finite skipped, `80/80` `valid`, `80/80` `pr_interfaces > 0`, `80/80` complete within-entity `copy_map` [`29` `complete_dockq_exact_match`, `51` `complete_dockq_copy_swap_vs_contact`], `80/80` geometry present, `0` mirror preferred).
  - `120/120` reused Stage-1b `Base_U` (40 rows / 20 unique structs) and `Orig_90_120` (40 Clean + 40 PermNull) rows passed within-entity `copy_map`, all-4-mask `risk_set_member_digest16` / `kept`, `idx == si`, and direct locked-coordinate regression (`0` backfill).
  - Common valid denominators across all 4 arms: Fixed-Top1 `8/8` (`pm2, pm4, sp8, DockQ, Q 3-terms, precision`); All-5 `40/40` (`pm2, pm4, sp8, DockQ, Q 3-terms, precision`); Geometry paired `40/40` Clean & `40/40` PermNull (`0` missing geometry).

## 3. Trajectory, Reversion & Manipulation Check
- **Matched-Interval Reversion (`ΣR / ΣD`, `D = pre_i - post_i`, `R = pre_{i+2} - post_i`)**:
  | Range (intervals/slot) | Clean Fixed | Clean S5 | PermNull Fixed | PermNull S5 |
  |---|---:|---:|---:|---:|
  | `90..118` (15, prefix) | `0.887040` | `0.845406` | `0.871020` | `0.832476` |
  | **`120..158` (20, pre-locked tail incl. `120->122`)** | **`0.742875`** | **`0.728102`** | **`0.721525`** | **`0.719272`** |
  | `122..158` (19, supplementary) | `0.707274` | `0.717696` | `0.705020` | `0.707246` |
- **Net Reversion Localization (`Orig_90_120`) & Post-160 Near-Plateau (`Ext_90_160`)**:
  - `Orig` `(b159 - post120) / (raw199 - post120)` net sum ratios: `99.932% / 100.053% / 99.416% / 99.800%` (localizes net reversion to `121..159` only; does NOT establish `gamma` causality).
  - `Ext` `b160_ad -> CPU raw199` mean near-plateau: `+0.02930 / +0.00041 / -0.02767 / -0.01216`, rising on `6/8, 19/40, 3/8, 18/40` (`0` exact equalities).
  - Tail VJP (`320` batches / `1,600` sample-steps): `1,596` updated, `4` zero-loss skipped, `0` fallback/bad-grad, `7` `g_rms > 0.003` (all lowered loss immediately), `2` exact `atom_cap_ratio == 1.0` hits (`9N9C u Clean s0 step158` P1 `13.7024 -> 12.1984`, P2 `8.2121 -> 6.8466`; peak cap ratio does not determine exact clipped atom count).
- **Manipulation Check**:
  - Fixed-Top1 (`8` cells, `[>=4/5, <4/5, und]`): `Base_U` `[0, 8, 0]` (`2/40`), `Clean_orig` `[0, 8, 0]` (`7/40`), `Clean_ext` `[0, 8, 0]` (`13/40`), `PermNull_orig` `[0, 8, 0]` (`11/40`), `PermNull_ext` `[0, 8, 0]` (`17/40`, accidental Clean `4/40`).
  - All-5 (`40` samples / `200` restraints): Clean own sat `48 -> 68/200` (`18/20` from `9N9C`; `>=4/5` samples `1 -> 4/40`, `8CBO` still `0/20`); PermNull own sat `41 -> 67/200` (`>=4/5` `0 -> 1/40`), accidental Clean `37 -> 36/200`. Own-packet RelV2 Huber loss fell on `40/40` Clean (`-41.81% / -44.46%`) and `40/40` PermNull (`-52.57% / -52.74%`), proving strong non-specific own-packet optimization.

## 4. Unrestrained Interface, Precision & DockQ Decomposition Results

### 4.1 Fixed-Top1 (`8/8` valid cells; embedded inside All-5, NOT an independent replicate)
| Contrast (`A - B`) | `ΔFnat ±2` (exact) | `uv+` | `ΔFnat ±4` | `ΔFnat sp8` | `ΔPrec ±2` | `ΔDockQ` (`fnat / iRMSD / LRMSD`) |
|---|---|---:|---:|---:|---:|---|
| `Clean_ext - Clean_orig` | `-0.00600` (`-3/500`) | `0/2` | `-0.01072` | `-0.00992` | `-0.00569` | `+0.00014` (`-0.00076 / +0.00009 / +0.00081`) |
| `Clean_ext - Base_U` | `-0.00600` (`-3/500`) | `0/2` | `-0.02936` | `-0.01754` | `-0.00340` | `-0.00009` (`-0.00205 / +0.00012 / +0.00184`) |
| `Clean_ext - PermNull_ext` | `+0.01128` (`519/46000`) | `0/2` | `+0.00714` | `+0.01285` | `+0.00444` | `+0.00318` (`+0.00312 / +0.00004 / +0.00002`) |
| `PermNull_ext - PermNull_orig` | `-0.00500` (`-1/200`) | `0/2` | `-0.01547` | `-0.00187` | `-0.00301` | `+0.00053` (`-0.00034 / +0.00006 / +0.00081`) |
| **`DiD (Clean - PermNull tail)`** | **`-0.00100` (`-1/1000`)** | — | — | — | **`-0.00268`** | **`-0.00039` (`-0.00042 / +0.00003 / +0.00000`)** |

- **Fixed-Top1 Per-Cell `Clean_ext vs Clean_orig`** (`unreduced pm2`, `FP`, `DockQ`):
  - `9N9C u P1 (s2)`: `0/92 -> 0/92`, `FP 188 -> 202`, `Q 0.01613 -> 0.01711` (`+0.00098`)
  - `9N9C u P2 (s2)`: `2/125 -> 2/125`, `FP 108 -> 111`, `Q 0.01334 -> 0.01343` (`+0.00009`)
  - `9N9C v P1 (s1)`: `0/92 -> 0/92`, `FP 216 -> 264`, `Q 0.01553 -> 0.01477` (`-0.00076`; **`ring_piercings 0 -> 2`, `newSN_vsB 2 -> 17`**)
  - `9N9C v P2 (s1)`: `9/125 -> 8/125`, `FP 157 -> 168`, `Q 0.02353 -> 0.02380` (`+0.00027`)
  - `8CBO u P1 (s4)`: `10/25 -> 10/25`, `FP 71 -> 72`, `Q 0.03234 -> 0.03425` (`+0.00191`)
  - `8CBO u P2 (s4)`: `0/29 -> 0/29`, `FP 62 -> 74`, `Q 0.03351 -> 0.03637` (`+0.00286`)
  - `8CBO v P1 (s1)`: `7/25 -> 6/25`, `FP 43 -> 51`, `Q 0.02867 -> 0.02921` (`+0.00054`)
  - `8CBO v P2 (s1)`: `0/29 -> 0/29`, `FP 43 -> 67`, `Q 0.02858 -> 0.02379` (`-0.00479`)

### 4.2 All-5 Same-Index Paired (`40/40` valid pairs; common 4-arm intersection = `40/40`)
| Contrast (`A - B`) | `ΔFnat ±2` (exact) | `ΔFnat ±4` | `ΔFnat sp8` | `ΔPrec ±2` | `ΔDockQ` (`fnat / iRMSD / LRMSD`) |
|---|---|---:|---:|---:|---|
| `Clean_ext - Clean_orig` | `-0.00451` (`-519/115000`) | `-0.01079` | `-0.00353` | `-0.00268` | `+0.00136` (`+0.00054 / +0.00008 / +0.00074`) |
| `Clean_ext - Base_U` | `-0.01055` (`-971/92000`) | `-0.02929` | `-0.02031` | `-0.00281` | `+0.00222` (`+0.00023 / +0.00012 / +0.00187`) |
| `Clean_ext - PermNull_ext` | `+0.00110` (`507/460000`) | `+0.00538` | `+0.00795` | `+0.00128` | `+0.00260` (`+0.00228 / +0.00005 / +0.00027`) |
| `PermNull_ext - PermNull_orig` | `-0.01174` (`-2701/230000`) | `-0.02685` | `-0.00848` | `-0.00635` | `-0.00064` (`-0.00124 / +0.00005 / +0.00055`) |
| **`DiD (Clean - PermNull tail)`** | **`+0.00723` (`1663/230000`)** | — | — | **`+0.00367`** | **`+0.00200` (`+0.00178 / +0.00003 / +0.00019`)** |

*Note on S5 DiD*: Positive `DiD` (`+0.00723`) occurs **solely because `PermNull` degraded more sharply (`-0.01174`) than `Clean` (`-0.00451`)**; both arms declined on `pm2`, `pm4`, `sp8`, and `precision`.

### 4.3 Diagnostic Huber Rerank (`8/8` valid; `vs Base_U` is rerank-vs-fixed, diagnostic only)
- `Clean_ext - Clean_orig`: `pm2 = -0.00821 (-151/18400)`, `dQ = +0.00286`, `prec = +0.00244`.
- `Clean_ext - Base_U` (rerank vs fixed): `pm2 = -0.03649 (-3357/92000)`, `dQ = +0.00179`, `prec = -0.00909`.
- `Clean_ext - PermNull_ext`: `pm2 = -0.05249 (-4829/92000)`, `dQ = -0.00376`, `prec = -0.00971`.
- `PermNull_ext - PermNull_orig`: `pm2 = +0.01800 (9/500)`, `dQ = +0.00251`, `prec = +0.00348`.
- `DiD`: `pm2 = -0.02621 (-2411/92000)`, `dQ = +0.00035`, `prec = -0.00104`.
- **Interface-Level Precision `pm2` (`kept == 0` out of `100` S5 / `20` fixed native interface records)**:
  - Fixed (`20` records): all 5 arms have `6` `kept==0` (`2` `FP>0`, `4` `FP==0` undefined).
  - All-5 (`100` records): `30` `kept==0` in every arm; undefined (`FP==0`): `Base_U 18`, `Clean_orig 19`, `Clean_ext 20`, `PermNull_orig 17`, `PermNull_ext 17`.
- **Exploratory `v1/v2` Ledger**: **100% `both_fail`** across both targets and all selectors (`0/40` `v1`/`v2` on Clean Ext; max DockQ: `Base_U 0.03227`, `Clean_orig 0.04210`, `Clean_ext 0.05782` [`9N9C u P1 s3`], `PermNull_orig 0.06606` [`9N9C u P2 s3`], `PermNull_ext 0.05766`).

## 5. Full Geometry, Clash & Separated `<1.5 Å` Close-Contact Audit
| Arm (All-5, `n=40/40` valid geom) | `breaks_cn/op` | `chiral_p/r` | `ring_pierce` | `clash_fail` (`<1.5 Å` pairs) | `newSN_vsBase` samples (pairs) | `newSN_vsModeRaw` samples (pairs) | Direct `Ext vs Orig` same-pair (`+/-`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base_U` (20 unique / 40 rows) | `0 / 0` | `0 / 0` | `0` | `2` (`4`) | `2` (`2`) | `N/A` | — |
| `Clean_orig (90..120)` | `0 / 0` | `0 / 0` | `0` | `3` (`7`) | `24` (`72`) | `3` (`4`) | — |
| **`Clean_ext (90..160)`** | **`1` (`2` breaks) / `0`** | **`0 / 0`** | **`1` (`2` rings)** | **`3` (`8`)** | **`24` (`77`, `+6/-6`)** | **`2` (`4`)** | **`+77 / -70`** |
| `PermNull_orig (90..120)` | `0 / 0` | `0 / 0` | `0` | `1` (`1`) | `23` (`64`) | `2` (`2`) | — |
| **`PermNull_ext (90..160)`** | **`0 / 0`** | **`0 / 0`** | **`1` (`1` ring)** | **`0` (`0`)** | **`32` (`110`, `+11/-2`)** | **`5` (`9`)** | **`+109 / -64`** |

- **Fixed-Top1 (`n=8/8`)**: `Clean_ext` had `1` ring-piercing sample (`9N9C v P1 s1`, `2` rings), `0` breaks/chiral/clash-fail, `newSN_vsBase` `9 -> 21` (`4/8` samples), `newSN_vsModeRaw` `0 -> 3` (`1/8`). `PermNull_ext` had `0` defects, `newSN_vsBase` `6 -> 5`.
- **All `6/80` `Ext` Defect/Clash-Fail Samples**:
  1. `9N9C_u_P1_Clean_s1` (non-fixed): **`breaks_cn = 2`**, `newSN = 1`
  2. `9N9C_v_P1_Clean_s1` (**fixed**): **`ring_piercings = 2`**, `newSN = 17`
  3. `8CBO_u_P1_Clean_s2`: `clash_gate_fail` (`clashes_lt15 = 1`, `lt2 = 10`), `newSN = 1`
  4. `8CBO_u_P2_Clean_s0`: `clash_gate_fail` (`clashes_lt15 = 1`, `lt2 = 12`), `newSN = 0`
  5. `8CBO_v_P1_Clean_s0`: `clash_gate_fail` (`clashes_lt15 = 6`, `lt2 = 30`), `newSN = 9`
  6. `8CBO_v_P2_PermNull_s4`: **`ring_piercings = 1`**, `newSN = 9`
- **Paired `Ext - Orig` (`40/40` valid)**: Clean `clash_fail +2/-2` (`+1` `<1.5 Å` pair), `newSN_vsBase +6/-6` samples (`+5` net pairs); PermNull `clash_fail +0/-1` (`-1` pair), `newSN_vsBase +11/-2` samples (`+46` net pairs). Direct all-pair totals (`Ext_rel vs Orig_rel` same-pair diffs) are reported strictly separately from `new-vs-Base_raw` net deltas.

## 6. Mechanistic Diagnostic: The 4 Clean `>=4/5` Satisfied Samples & `9N9C v P1` Fixed Outlier
*(Diagnostic subset only — does NOT replace the full `40`-sample pool.)*
| Sample | `Base_U` (`Q`, `pm2`, `FP`, `sat/L`) | `Orig (90..120)` (`Q`, `pm2`, `FP`, `sat/L`, `newSN`) | `Ext (90..160)` (`Q`, `pm2`, `FP`, `sat/L`, `newSN`, defects) |
|---|---|---|---|
| `9N9C u P2 s3` (Clean) | `0.01374`, `0/125`, `121`, `0/5 (15.49)` | `0.02684`, `10/125`, `117`, `2/5 (17.79)`, `2` | **`0.02731`**, `9/125`, `129`, **`4/5 (0.005)`**, `2`, `0` defects |
| `9N9C u P1 s4` (Clean) | `0.01679`, `0/92`, `208`, `0/5 (67.26)` | `0.03363`, `2/92`, `226`, `4/5 (3.01)`, `0` | **`0.03480`**, `2/92`, `222`, **`4/5 (0.453)`**, `0`, `0` defects |
| `9N9C u P2 s4` (Clean) | `0.01679`, `2/125`, `160`, `1/5 (25.52)` | `0.02918`, `10/125`, `135`, `3/5 (14.17)`, `0` | `0.03349`, `13/125`, `139`, `4/5 (7.220)`, `1`, `0` defects |
| `9N9C v P1 s4` (Clean) | `0.01052`, `0/92`, `242`, `1/5 (35.58)` | `0.01366`, `0/92`, `213`, `1/5 (31.68)`, `2` (`clash15=5`) | `0.01477`, `0/92`, `229`, `4/5 (3.364)`, `13`, `0` defects |
| `9N9C v P1 s1` (Clean, fixed) | `0.02056`, `0/92`, `163`, `1/5 (67.72)` | `0.01553`, `0/92`, `216`, `2/5 (16.22)`, `2` | `0.01477`, `0/92`, `264`, `2/5 (5.057)`, `17`, **`ring_pierce=2`** |
| `9N9C u P2 s3` (PermNull) | `0.01374`, `0/125`, `121`, `0/5 (15.49)` | `0.06606`, `24/125`, `164`, `3/5 (13.17)`, `3` | `0.05766`, `21/125`, `170`, `4/5 (5.801)`, `4`, `0` defects |

## 7. Scientific Conclusion & Next-Stage Pivot
Stage-1, Stage-1b, and Stage-1c together provide a clean, falsifiable mechanistic closure on diffusion-time sparse-distance VJP against an unconditioned `protenix-v2` trunk:
1. Even when sparse `18 Å` upper-bound restraints are driven to near-zero loss (`L = 0.005`, `4/5` satisfied, clean geometry), **the frozen wrong-basin `z_trunk` keeps the global protein-RNA complex pinned at `DockQ ~ 0.02–0.03`**, while pushing VJP into late steps (`122..160`) adds peptide breaks, ring piercings, false contacts, and `<1.5 Å` close contacts on both Clean and PermNull.
2. **Next-Stage Breakthrough Research Directions (to brainstorm & pre-lock with Codex #1 & #2 before any execution)**:
   - **Pivot 1 — Zero-Shot Trunk-Space `Δz` Steering on `protenix-v2`**: Optimize sparse cross-chain `Δz` (`Δz_intra = 0`) before `PairformerStack` blocks via `DistogramHead(z_out)` upper-bound probability loss so 48 Pairformer triangle blocks propagate sparse clues into a globally consistent docking basin, then run 100% unmodified clean diffusion (inspired by `arXiv:2610.08937`).
   - **Pivot 2 — Training-Free `CAST` / `Boltz`-style Rigid-Body Site + Feynman-Kac Particle Steering across Diverse `z_k` Conditionings on `protenix-v2`**: No denoiser VJP; combine rigid-body centroid translation (preserving internal geometry) + steric/chiral potentials + FK resampling across multiple MSA-subsample/dropout `z_k` trunks (inspired by `arXiv:2611.34973`).
   - **Pivot 3 — Pretrained Trunk-Conditioned Control (`Boltz-2` `ContactConditioning` + `FK Steering` on `boltz2_conf.ckpt`, cutoff `2023-06-01`) + Wet-Lab Modality Density (eCLIP Pocket Footprint + Attractive/Repulsive Constraints, `AIMS-Fold` `arXiv:2605.26192`)**: Separate "trunk conditioning deficit" vs "5-pair `18 Å` information insufficiency" on the exact same `9N9C`/`8CBO` dev targets!
