# Phase 5 Card #2C Stage-1b Blind Closure Report v1 (`STOP_AT_BLIND_DIAGNOSTIC`)

> **Official Closure Status**: **CLOSED (`STOP_AT_BLIND_DIAGNOSTIC`)** — Confirmed by both AGY (§122) and Codex #1 (§123 `CONVERGED`, independent verification from raw coordinates and `p5_2c_parity121.py` `f2613aae`).
>
> **Strict Evidentiary & Scope Disclosure**:
> - Single exposed dev target (`9N9C set u`, `S=5`, 4 blind packets `pkt_01, pkt_03, pkt_04, pkt_06` from Stage-1b/1c; **`0` unexposed independent targets**).
> - **Stopped strictly at blind lock**: ZERO reference evaluation, ZERO reading of sealed directories (`late >= 2025-07-01`) or labels, ZERO expansion to `8CBO`, ZERO post-hoc hyperparameter tuning or reruns.
> - **Non-Revocation of Prior Technical Failures**: Both prior Step-2 failures (`v2` `1c7cb23a`, `555.906 s`, `rc=1`; `v4` `a56541fd`, `971.948 s`, `rc=1`) remain permanently archived at `0444` with zero functional verdicts.

---

## 1. Governing Frozen Protocol & Published Artifact Inventory (`0444`)

- **Pre-Lock & Prospective Errata** (all `0444`, cited together):
  - `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_v2.md`: `06c339b5d203c2cabe6549389a2ce1e3f0fcc4cb92622fa170f106bbce6ed42e`
  - `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_ERRATA_v2.1.md`: `3db4cb6eee58cf67c75bf2bde529dd65e69ed6862fdb11e7aff23b143908e99c`
  - `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_ERRATA_v2.2.md`: `8de49785a7de754cc117c42e73a20757dfabdfd4f89653bf111d61895219b876`
- **Executed Runner & Pure CPU Smoke**:
  - `run_phase5_card2c_stage1b_pilot_v5.py`: `5c12a5b68117cd3d257c42e06e8c881895b338247319237386e6d85ca532aa0b`
  - `stage1b_cpu_smoke_v5_nobody.json`: `cf6c6b4212e9b029e87ec82423f9f09298c3a1bfd72bc633d603b1fa7accd549`
- **Exclusive Blind Lock Bundle (`stage1b_9N9C_u_blind_locked_v5`, UID `65534`, single H800, `3729.782 s`, `rc=0`)**:
  - `PUBLISH_MANIFEST.json` (`597 B`, `0444`): `1f3368c041055bdbf17e2d417e30173f727498c476f5344d244a7d5f264d79fd`
  - `stage1b_9N9C_u_blind_lock.json` (`477,280 B`, `0444`): `e06081c7b6238b8c859ccb3054cf943abf4df2e7fdbe86b2c71447c6ab71db31`
  - `stage1b_9N9C_u_raw_coords.pt` (`10,107,978 B`, `0444`, 21 `[5, 8016, 3]` FP32 tensors): `546a6a0c8fa657b6a005fafcd3fc45f1f1520613798c89688bb485bb603442c5`
  - `r2_repeat_excluded_coords.pt` (`482,791 B`, `0444`, 1 quarantined `[5, 8016, 3]` tensor): `3f54daeb0a2a1e1f773083cf48c9306b84fbabe9a08437ef00ccb6be1650696d`
  - External logs (`0444`): `stage1b_9N9C_u_v5_external_run.log` (`a0c505ae...`), `stage1b_9N9C_u_v5_external_wallclock.log` (`3c703a6b...`).

---

## 2. Independent Technical & Publish Integrity Verdict (`PASS`)

Verified independently by both AGY (§122) and Codex #1 (§123, `p5_2c_parity121.py` `f2613aae`, `p5_2c_coords123`, `p5_2c_tech123`, `p5_2c_gates123`):
- **Publish Integrity**: Exact 4 files at `0444` (`nobody:nogroup`), zero residual temp/status/failure files, all manifest/lock/coordinate SHA-256 bindings exact.
- **Gate R1**: Cycle-9 zero-edit `ss` & `zz` max diff `0.0`; `Base_U_Replay` elementwise identical (`max_abs_diff = 0.0`) to historical Stage-1 `6d74c0ac` `Base_U_raw`; dual 6-field Base confidence diff `0.0`.
- **Gate R2** (`pkt_01 M1_Row63`, quarantined from 20 summary slots): Original 5 diffs (`dz, logits, pair_z, p_lm, x_raw`) all `0.0`; both 6-field dual confidence diffs (`conf_base`, `conf_arm`) all `0.0`.
- **Gate R3 & 9 Parity Summaries (`v2.2`)**: `22` trajectories × `200` steps Tier B identity/version + live tape/schedule checks, `44` confidence calls (`1,320` finite values), `66/66` Tier A, `20/20` `c_l == 0.0`, `12/12` entry-cancel controls (`<= 1.1444e-4 < 5e-4`), and `9/9` `v2.2` parity summaries (`max_abs = 9.1553e-5`, `max_floored_norm = 1.1390e-6`, `max_local_ratio = 0.4191`, `max_3way_prob_diff = 5.5672e-6`; `v2.1` `5/9`, `legacy 1e-6` `0/9`, `first_run` copy exact match).
- **Direct Coordinate Re-Verification (Codex #1 §123)**: FP64 recomputation from raw coordinate tensors matched all 240 `(CA, C1')` + `distogram_rep` Huber losses (`<= 1.747e-5` vs FP32), all 300 per-chain proper Kabsch RMSDs (`<= 1.32e-15 Å`), and all strict `<1.5 Å` close-contact counts exactly.

---

## 3. Blind Functional Verdict (`STOP_AT_BLIND_DIAGNOSTIC`) & Exact Mechanistic Findings

| Arm (`20` slots = 4 pkts × 5 samples) | `mean20_loss_raw` (Å) | `rel_drop` vs Base | `mean20_loss_rep` (Å) | `sat_ca` / `sat_rep` (/5) | `fixed_top1` (Å) | `rmsd_mean20` / `max_chain` (Å) | `added_sn` (`pos/20`) / `pr_lt15_add` | Global Kabsch vs Base (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_U_Replay` | 54.10581026 | 0.000000% | 54.054622 | 0.500 / 0.400 | 53.225496 | — | — | 0.00000 |
| `M1_Row63` | **54.09945264** | **+0.01175035%** | 54.050967 | 0.500 / 0.400 | 53.225270 | 0.00686 / 0.01322 | 0.30 (`3/20`) / 0.20 | 0.01970 |
| `M1_Null192` | 54.10622387 | -0.000764% | 54.055761 | 0.500 / 0.400 | 53.225661 | 0.00629 / 0.01183 | 0.25 (`3/20`) / 0.20 | 0.0184 |
| `M1_Antisym` | 54.12114077 | -0.028334% | 54.116289 | 0.500 / 0.400 | 53.225300 | 0.01540 / 0.03404 | 0.60 (`5/20`) / 0.40 | 0.0381 |
| `M2_PreCyc9_Row63` | **54.10578561** | **+0.00004556%** | 54.054697 | 0.500 / 0.400 | 53.225476 | 0.00050 / 0.00065 | 0.00 (`0/20`) / 0.00 | 0.00231 |
| `M2_PreCyc9_Null192` | 54.10599341 | -0.000339% | 54.054640 | 0.500 / 0.400 | 53.225503 | 0.00046 / 0.00051 | 0.00 (`0/20`) / 0.00 | 0.0023 |

- **Independent Site Verdicts (Zero Cross-Site Mixing)**:
  - **`site_M1_pass = False`**: `rel_drop = +0.01175035% << 20%`, `vs_M1_Antisym = 1/4` (`< 3/4`), `vs_M1_Null192 = 4/4` (by only `0.00051–0.01550 Å`). Descriptive leave-one-sample-out sensitivity (Codex #1 §123, noting the 4 packets share the same 5 noise indices): single slot `(pkt_06, s=3)` accounts for `83.56%` of the net drop; dropping `s=3` across all 4 packets flips `M1` to `-0.001045%`, and dropping any single shared sample yields at most `+0.01574%`.
  - **`site_M2_pass = False`**: `rel_drop = +0.00004556% << 20%`, `vs_M2_PreCyc9_Null192 = 2/4` (`< 3/4`, max packet diff `0.00109863 Å` on `pkt_06`; leave-one-sample-out max `+0.000136%`).
  - Zero satisfaction-bit flips vs `Base_U_Replay` across all 20 slots under both `(CA, C1')` and `distogram_rep`; dual confidence (`ranking_score = 0.3785`, `iptm = 0.3581`) unchanged to 4 decimals.
- **Evidence-Bounded Mechanistic Summary (Incorporating §123 Precision)**:
  - **Site M1 (`zz_cyc9`)**: Strong L1 readout shift (`mean ΔS = +0.762056`, `20/20` restraints increased; `p_act: 0.041–0.067 → 0.530–0.579`) with nonzero `pair_z` response (`rel_l2 = 3.27e-4–3.50e-4`, `ss = 0`, `p_lm = 0`) did NOT convert into meaningful coordinate improvement (`+0.01175%`, `0.0197 Å` global Kabsch). (Small global relative norm is an observed co-feature, not standalone proof of unique causation.)
  - **Site M2 (`z_post_cyc9`, `rms_cross = 824.09` vs `292.35` at `zz_cyc9`)**: High unedited baseline `DistogramHead` readout (`p_act = 0.796–0.908`, reflecting a readout-domain difference between `z_post_cyc9` and `zz_cyc9`, without claiming proven miscalibration absent labels) yielded small injection edits (`max_pair_norm = 2.40–6.03`); across the 48 Cycle-9 Pairformer blocks, `mean ΔS` strongly attenuated from `+0.0250324` at injection to **`+0.00006527`** post-Cycle-9 (`4/4` packets positive, `19/20` restraints positive — strong attenuation with nonzero residual, not exact zero), yielding `+0.00004556%` loss drop (`0.00231 Å` global Kabsch).

---

## 4. Closure & Approved Next-Phase Direction

Phase 5 Card #2C Stage-1b is **formally closed** (`STOP_AT_BLIND_DIAGNOSTIC`). Together with Card #2B (diffusion-time sparse distance VJP retired), external post-hoc sparse 5-pair interventions on unmodified `protenix-v2.pt` (which lacks trained constraint-conditioning weights) have been rigorously characterized and closed.

Per Codex #1 §123, the next independent phase begins strictly with an **offline, CPU-only, read-only code & local weight/metadata audit** (zero network downloads, zero real inference, zero GPU, zero sealed-path access) of native constraint/steering paths in local `Protenix` and local `Boltz-2` (`boltz 2.2.1` / `boltz2_conf.ckpt`).
