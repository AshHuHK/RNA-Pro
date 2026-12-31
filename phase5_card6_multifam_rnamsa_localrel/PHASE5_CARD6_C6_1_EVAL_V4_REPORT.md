# Phase 5 Card #6 (`C6-1`) Official Locked Gate 3C (`eval_v4`) Reference Evaluation Report & Forensic `dockq_worker_v2` Missingness Diagnosis

- **Batch ID**: `PHASE5_CARD6_C6_1_LOCKED_ONCE_V2_20261230`
- **Evaluation State**: `LOCKED_EVALUATION_COMPLETED_ONCE` (immutably frozen `0444 / 0555 / 0500`)
- **Primary Timestamps (UTC)**:
  - `eval_v4` External Start -> End: `2026-12-31T07:28:54Z` -> `2026-12-31T07:42:00Z` (`wall = 786.198538 s`, internal `total_eval_wall_s = 778.854 s`, `rc = 0`)
  - `fetch_started_utc`: `2026-12-31T07:28:58Z` | `first_ref_downloaded_utc`: `2026-12-31T07:28:59Z` | `first_score_visible_utc`: `2026-12-31T07:30:14Z` | `eval_finished_utc`: `2026-12-31T07:41:57Z`
- **Scope**: Track-1 Strict Clean = **`N = 0` (`NO_ESTIMAND`)**; Track-2 Conditional Finite Cohort = **`N = 12, G = 12`** (`CE = TE = 1/12`, finite-cohort descriptive scope ONLY; ZERO population generalization claim).

---

## 1. Frozen Provenance & Mandatory Pre-Release Disclosures

### 1.1 Prior `eval_v3` Phase-A Zero-Score Halt & Re-Download Disclosure (Mandatory per Codex #1 `§313.1`)
1. **Preflight empty-dir halt (zero network, no global lock)**: `2026-12-31T07:14:27Z–07:14:32Z` (`live_gate3c_c6_1_eval_v3_external_ledger.json`, `297 B | 0444 0:0 | 92d2e24361e757a4a8c3dc2ff5ab45a1d6929430eeb486991827a24d9b02aa4f`, `rc = 1`, `global_lock_exists = false`).
2. **`eval_v3` Phase-A zero-score halt on `T06 (9KBY)`**: `2026-12-31T07:15:29Z–07:15:45Z` (`live_gate3c_c6_1_eval_v3_run_external_ledger.json`, `359 B | 0444 0:0 | 2c14d0b31be85202285d2a62af1625ad5ae56b192b736ca850308733ff673327`, `wall = 15.919573 s`, `rc = 1`; global lock `card6_gate3c_c6_1_global_single_exec_ledger_v3.json`, `1,658 B | 0444 0:0 | c2e245bd292af714c6936b6a2a6e6fb2391a76c371fa0b66c3f0f768d388dc6e`).
   - Downloaded `T01..T06` references into `live_gate3c_c6_1_refs_v3_root/` (`0500 0:0`, preserved untouched) and halted at `T06 (9KBY)` (`ERR_REVISION_BINDING_MISMATCH_9KBY`) because `eval_v3` did not filter `_pdbx_audit_revision_history` by `data_content_type == "Structure model"` (trailing `'EM metadata' (2, 0)` row).
   - `first_score_visible_utc = null`, `completed_tids = []`, `eval_finished_utc = null`, empty `live_gate3c_c6_1_eval_v3_out/` — **zero prediction scores were computed or viewed**. References for `T01..T06` were thus contacted prior to `eval_v4`; this run is NOT described as a first-ever reference download.
3. **Authorized single-shot `eval_v4` execution (`§313 CONVERGED`)**:
   - Surgical `eval_phase5_card6_c6_1_locked_once_v4.py` (`112,197 B | 0444 0:0 | 6d1a9f7a2935b173815394352b63e540facb921dfc0e004b6c4705ff1f94518c`) filtered `_pdbx_audit_revision_history` strictly to `'Structure model'`, cryptographically verified the halted `v3` lock (`c2e245bd...`), and executed once via Clash proxy (`http://127.0.0.1:7890`) on the unmodified frozen `live_gate3b_c6_1_blind_v4_out/` (`4d5c6c79...`) and zero-GPU audit (`c2cf1f90...`).
   - All `12/12` Phase-A authoritative entry CIF `'Structure model'` revision bindings + `-assembly1.cif.gz` `XXXX` title/entity-poly exact matches + bijective BA1 chain assignments passed `12/12` (`native_self_check_ok = true` on `12/12`).

### 1.2 Other Mandatory Permanent Disclosures
- **Step 2A `v4 -> v5` prefilter disclosure**: Attempt #1 (`v4`) failed closed on 5-aa peptide `9UJU|E3`; `v5` switched MMseqs2 prefilter to `--prefilter-mode 1 --min-ungapped-score 1 -e 1e9` prior to obtaining a valid graph.
- **`nhmmer` argv deviation & replay**: Protenix `search.py` omitted explicit `--incE 1e-3` (using `-E 0.001` + HMMER 3.4 default `--incE 0.01`); post-hoc read-only replay verified `13/13` RNAs byte-identical to explicit `-E 0.001 --incE 0.001`.
- **Database cutoffs**: Contemporary ColabFold protein MSA DB cutoff and local `rfam_14_9_af3_c90.fa` (`d7451e28`) content cutoff / target-derived exclusion are **UNKNOWN**.
- **Gate 3 `v3 -> v4` equivalence scope (Codex #1 `§309.3`)**: `T01..T05` `.pt` raw bytes matched `v3` Attempt #1 100% bit-for-bit and `T09` matched the bound `v4` pilot (`cd3f4a02...`, 2 consecutive passes in 1 process); synthetic non-zero-weight CPU checks on `1000×1001×4 / 1539²×4 / 1970²×4` showed up to `4.47e-8` float diff. No universal byte-equivalence across untested shapes is claimed, and `T06` `v3` OOM is not attributed to any specific operator beyond the failure ledger.
- **Subgroup & Regression Monitoring Boundaries**: `G_active = 6` (`T01, T03, T07, T08, T09, T11`) vs `6` inactive (`T02, T04, T05, T06, T10, T12`) is strictly **DESCRIPTIVE_ONLY** and never causal. `R1–R4` are regression monitoring alarms (`INDETERMINATE` is NEVER a pass; zero alarms does NOT prove non-inferiority).

### 1.3 Frozen `eval_v4` Output Anchors
| Artifact (`phase5_card6_multifam_rnamsa_localrel/`) | Bytes | Mode | Full SHA-256 |
| :--- | ---: | :--- | :--- |
| `live_gate3c_c6_1_eval_v4_out/card6_gate3c_c6_1_locked_reference_evaluation_v2_root.json` | `2,248,150` | `0444 0:0` (dir `0555`) | `14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58` |
| `card6_gate3c_c6_1_global_single_exec_ledger_v4.json` | `1,783` | `0444 0:0` | `a8c76c1ccdcf7e8e44d35dbf3a5d0568226ec7d8cb9c513e46ec1f2c47d416f4` |
| `live_gate3c_c6_1_eval_v4_external_ledger.json` | `704` | `0444 0:0` | `206314d116842ae4f193434b8341733655bbfddaf20c22802cd23c72438a2cbe` |
| `live_gate3c_c6_1_refs_v4_root/` | — | `0500 0:0` | Frozen root-only reference vault (`T01..T12`) |

---

## 2. Official Locked Results (`eval_v4`, `14fc0ce3...`)

> **Important**: Four targets (`T08 9M7U`, `T09 9UJU`, `T11 9LV7`, `T12 9V7X`, covering `3/6` `PROVEN_ACTIVE` targets and `1/6` `PROVEN_INACTIVE` target) produced `INCOMPLETE_OR_NONFINITE_PR_INTERFACES` (`UNKNOWN`) across all `160` slots due to a deterministic `dict` insertion-order bug in frozen `dockq_card6_full_iface_worker_v2.py` (`5bd6799e...`, see Section 4). In this official locked receipt, they are strictly accounted as missing (`?` / `DELIVERED_EVAL_INCOMPLETE`), never dropped or silently re-scored.

### 2.1 Sole Primary Contrast (`M1_LREL vs M0_LREL`, `Y_prim`, `N = 12, G = 12`, `CE = TE = 1/12`)
| Contrast | Endpoint | `D` (Complete Fraction) | 9-Cell Counts (`00, 01, 0?, 10, 11, 1?, ?0, ?1, ??`) | Exact `A` | Exact `A / D` | Missing-Data Admissible Range (NOT a CI) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`M1_LREL vs M0_LREL` (SOLE PRIMARY)** | `Y_prim` | **`2/3` (`8/12`)** | `00:6, 11:2, ??:4` (all other cells `0`) | **`0`** | **`0`** | **`[-1/3, +1/3]`** |

- **Leave-one-cluster-out (`LOCO`)**: Dropping any of the 8 determinable clusters (`C01..C07, C10`) gives `A = 0, D = 7/11, range = [-4/11, +4/11]`; dropping any of the 4 missing clusters (`C08, C09, C11, C12`) gives `A = 0, D = 8/11, range = [-3/11, +3/11]`.
- **Standalone Descriptive Subgroups (`M1_LREL vs M0_LREL`, `Y_prim`, NEVER causal)**:
  - `PROVEN_ACTIVE` (`G_active = 6`: `T01, T03, T07, T08, T09, T11`): `9-cell = {00:2, 11:1, ??:3}`, `D_cond = 1/2`, `A_cond = 0`, `range = [-1/2, +1/2]` (`A_sub = 0, D_sub = 1/4, W_sub = 1/2, contrib_range = [-1/4, +1/4]`).
  - `PROVEN_INACTIVE` (`6`: `T02, T04, T05, T06, T10, T12`): `9-cell = {00:4, 11:1, ??:1}`, `D_cond = 5/6`, `A_cond = 0`, `range = [-1/6, +1/6]` (`A_sub = 0, D_sub = 5/12, W_sub = 1/2, contrib_range = [-1/12, +1/12]`).

### 2.2 Secondary Binary Contrasts (`Y_prim`), Auxiliary `Y_raw`, & Standalone `2×2` Interaction (`D_all4`)
| Contrast | Endpoint | `D` | 9-Cell Counts | Exact `A` | Exact `A / D` | Exact Missing-Data Admissible Range |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`M0_LREL vs M0_RAW`** | `Y_prim` | `2/3` | `00:6, 01:2, 0?:3, ??:1` | **`+1/6` (`+0.1667`)** | **`+1/4` (`+0.2500`)** | **`[+1/12, +1/2]`** *(strictly `> 0`!)* |
| **`M1_LREL vs M1_RAW`** | `Y_prim` | `2/3` | `00:6, 01:2, 0?:3, ??:1` | **`+1/6` (`+0.1667`)** | **`+1/4` (`+0.2500`)** | **`[+1/12, +1/2]`** *(strictly `> 0`!)* |
| **`M1_LREL vs M0_RAW`** | `Y_prim` | `2/3` | `00:6, 01:2, 0?:3, ??:1` | **`+1/6` (`+0.1667`)** | **`+1/4` (`+0.2500`)** | **`[+1/12, +1/2]`** *(strictly `> 0`!)* |
| `M1_RAW vs M0_RAW` | `Y_prim` | `11/12` | `00:11, ??:1` | `0` | `0` | `[-1/12, +1/12]` |
| `M0_LREL vs M0_RAW` | `Y_raw` (aux) | `2/3` | `00:6, 11:2, ??:4` | `0` | `0` | `[-1/3, +1/3]` |
| `M1_LREL vs M0_LREL` | `Y_raw` (aux) | `2/3` | `00:6, 11:2, ??:4` | `0` | `0` | `[-1/3, +1/3]` |
| `M1_LREL vs M1_RAW` | `Y_raw` (aux) | `2/3` | `00:6, 11:2, ??:4` | `0` | `0` | `[-1/3, +1/3]` |
| `M1_RAW vs M0_RAW` | `Y_raw` (aux) | `2/3` | `00:6, 11:2, ??:4` | `0` | `0` | `[-1/3, +1/3]` |

- **Standalone `2×2` Interaction (`(M1_LREL - M1_RAW) - (M0_LREL - M0_RAW)` on `Y_prim`, common 4-arm set `D_all4`)**: `n_complete_4arm = 8`, `D_all4 = 2/3`, `B_orig_contrib = 0`, `I_hat_cond = 0`, `exact_full_cohort_range = [-5/12, +5/12]`.

### 2.3 Separate Physical-Feasibility Delivery (`J`) 5-State Transitions & 7-State Arm Dispositions
| Arm | Feasible Slots (`/120`) | Complete PR-DockQ Slots (`/120`) | `J = 1` (`/12`) | `Y_prim = 1` (`/12`) | `Y_raw = 1` (`/12`) | 7-State Dispositions (`2N = 24` sets) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `M0_RAW` | `7 / 120` | `80 / 120` | `1 / 12` | `0 / 12` | `2 / 12` | `NO_SOLUTION: 22`, `DELIVERED_EVAL_INCOMPLETE: 2` |
| `M0_LREL` | **`110 / 120`** | `80 / 120` | **`11 / 12`** | **`2 / 12`** | `2 / 12` | `DELIVERED_PASS: 4`, `DELIVERED_FAIL: 11`, `DELIVERED_EVAL_INCOMPLETE: 8`, `NO_SOLUTION: 1` |
| `M1_RAW` | `6 / 120` | `80 / 120` | `1 / 12` | `0 / 12` | `2 / 12` | `NO_SOLUTION: 22`, `DELIVERED_EVAL_INCOMPLETE: 2` |
| `M1_LREL` | **`109 / 120`** | `80 / 120` | **`11 / 12`** | **`2 / 12`** | `2 / 12` | `DELIVERED_PASS: 4`, `DELIVERED_FAIL: 10`, `DELIVERED_EVAL_INCOMPLETE: 8`, `NO_SOLUTION: 2` |

- **5-State `J` Transitions**:
  - `M0_LREL vs M0_RAW`: `N=12`: `1 BOTH_DELIV (T09), 10 NEWLY_DELIV, 0 LOST, 1 BOTH_INFEAS (T07), 0 UNKNOWN` (`2N=24`: `2 / 21 / 0 / 1 / 0`).
  - `M1_LREL vs M1_RAW`: `N=12`: `1 BOTH_DELIV (T09), 10 NEWLY_DELIV, 0 LOST, 1 BOTH_INFEAS (T07), 0 UNKNOWN` (`2N=24`: `2 / 20 / 0 / 2 / 0`).
  - `M1_LREL vs M0_LREL`: `N=12`: `11 BOTH_DELIV, 0 NEWLY, 0 LOST, 1 BOTH_INFEAS (T07), 0 UNKNOWN` (`2N=24`: `22 / 0 / 1 (T07:u) / 1 / 0`).
- **Sample-Switching (`2N = 24` sets)**:
  - `M0_LREL vs M0_RAW`: `21` raw-infeasible->lrel-selected, `0` raw-selected->lrel-none, `1` same-slot (`T09:u`), `1` switched-slot (`T09:v`: `s1 -> s4`), `1` both-none (`T07:v`).
  - `M1_LREL vs M1_RAW`: `20` raw-infeasible->lrel-selected, `0` raw-selected->lrel-none, `1` same-slot (`T09:u`), `1` switched-slot (`T09:v`: `s0 -> s4`), `2` both-none (`T07:u,v`).

### 2.4 Regression Monitoring Alarms (`R1–R4`, `INDETERMINATE_IS_NOT_PASS`)
- **`M0_LREL vs M0_RAW`** & **`M1_LREL vs M1_RAW`**:
  - `any_alarm_triggered = false`, `any_alarm_indeterminate = true`, `all_alarms_determinably_clear = false`.
  - **On ALL `8/12` evaluated targets (`80/120` valid slots)**: `R3` is **`DETERMINABLY_NOT_TRIGGERED` on `8/8`** (`max` drop across all 8 targets is only `-0.000443` on `T05`, `45×` smaller than the `-0.020` alarm threshold!); pooled valid-80 `pr_dockq_equal` mean delta is **`+0.000012`** (`M0`) and **`-0.000039`** (`M1`).
  - **Cohort-wide `R1, R2, R3, R4`**: strictly **`INDETERMINATE_DUE_TO_MISSINGNESS`** (`R4_CE` admissible range `[-0.333325, +0.333342]` M0, `[-0.333359, +0.333307]` M1) solely because `T08, T09, T11, T12` (`4/12`) have `k_valid = 0` in `eval_v4`.

### 2.5 Slot-Matched Paired Continuous Contrasts (`80/120` valid slots; `30/60` in `G_active = 6`)
| Contrast & Scope | `geom_feasible` (`n=120/60`) | `pr_dockq_equal` | `pr_irmsd` (Å, lower better) | `pr_lrmsd` (Å, lower better) | `rna_c1p_rmsd` (Å, lower better) | `rna_intrachain_bp_f1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_LREL - M0_RAW` (Full `N=12`) | **`+0.8583`** (`103/0`) | `+0.00001` (`48/20`, `[-0.012,+0.003]`) | `-0.0033` (`62/18`) | `-0.0054` (`51/29`) | `+0.0010` (`38/32`, `n=70`) | `-0.0036` (`1/6`, `n=60`) |
| `M1_LREL - M1_RAW` (Full `N=12`) | **`+0.8583`** (`103/0`) | `-0.00004` (`40/26`, `[-0.012,+0.003]`) | `-0.0027` (`59/21`) | `-0.0021` (`41/39`) | `+0.0008` (`39/31`, `n=70`) | `-0.0006` (`0/1`, `n=60`) |
| `M1_LREL - M0_LREL` (Full `N=12`) | `-0.0083` (`1/2`) | `+0.00550` (`26/4`, `[-0.013,+0.137]`) | `-0.8994` (`21/9`) | `-1.8353` (`23/7`) | `-0.2277` (`20/10`, `n=70`) | `+0.0105` (`9/0`, `n=60`) |
| `M1_LREL - M0_LREL` (`G_active=6`, desc.) | `-0.0167` (`1/2`) | **`+0.01468`** (`26/4`, `[-0.013,+0.137]`) | **`-2.3983`** (`21/9`) | **`-4.8942`** (`23/7`) | **`-0.5313`** (`20/10`, `n=30`) | **`+0.0209`** (`9/0`, `n=30`) |

- **`same_raw_top1` before/after (`2N = 24` sets, `16/24` valid for DockQ, `14/24` for RNA fold)**:
  - `M0_LREL - M0_RAW`: `geom_feasible = +0.875` (`21` improved, `0` worsened), `pr_dockq = -0.00058` (`8` imp / `6` wor), `pr_irmsd = -0.0028 Å`, `prot_lddt = -0.00152`, `rna_lddt = -0.00316`, `rna_bp_f1 = +0.00439` (`1/0`).
  - `M1_LREL - M1_RAW`: `geom_feasible = +0.875` (`21` improved, `0` worsened), `pr_dockq = -0.00066` (`7` imp / `7` wor), `pr_irmsd = -0.00187 Å`, `prot_lddt = -0.00143`, `rna_lddt = -0.00304`, `rna_bp_f1 = -0.00321` (`0/1`).

---

## 3. Complete Per-Target Table (`T01..T12`)

| TID | PDB | Len | Active Status | Native Chains & PR Ifaces | `M0_RAW` (`J/Yp/Yr`) | `M0_LREL` (`J/Yp/Yr`, `u/v` DockQ) | `M1_LREL` (`J/Yp/Yr`, `u/v` DockQ) | Key Observation |
| :--- | :--- | ---: | :--- | :--- | :---: | :--- | :--- | :--- |
| `T01` | `9W4R` | 1419 | `PROVEN_ACTIVE` | `A:P, B:P, C:R` (`AC,BC`) | `0/0/0` | `1/0/0` (`0.128 / 0.111`) | `1/0/0` (`0.122 / 0.128`) | Both fail `<0.23`; `LocalRel` rescues `J: 0->1` |
| `T02` | `21WE` | 1227 | `PROVEN_INACTIVE` | `A:P, B:R` (`AB`) | `0/0/0` | `1/0/0` (`0.230 / 0.209`) | `1/0/0` (`0.230 / 0.209`) | `u` passes `0.230`, `v=0.209 < 0.23` -> `Y_prim=0` |
| `T03` | `9LKJ` | 1539 | `PROVEN_ACTIVE` | `A:P, B:P, C:R` (`AC,BC`) | `0/0/1` | **`1/1/1` (`0.293 / 0.318`)** | **`1/1/1` (`0.304 / 0.336`)** | `LocalRel` rescues `Y_prim: 0->1`; `M1` adds `+0.011/+0.018` DockQ |
| `T04` | `9VVA` | 224 | `PROVEN_INACTIVE` | `A:P, B:R` (`AB`) | `0/0/0` | `1/0/0` (`0.096 / 0.077`) | `1/0/0` (`0.096 / 0.077`) | Wrong global pose (`DockQ ~0.08–0.10`) |
| `T05` | `9NEP` | 602 | `PROVEN_INACTIVE` | `A:P, B:R` (`AB`) | `0/0/0` | `1/0/0` (`0.023 / 0.046`) | `1/0/0` (`0.023 / 0.046`) | Wrong global pose (`DockQ ~0.02–0.05`) |
| `T06` | `9KBY` | 1790 | `PROVEN_INACTIVE` | `A:P, B:R` (`AB`) | `0/0/0` | `1/0/0` (`0.005 / 0.004`) | `1/0/0` (`0.005 / 0.004`) | Wrong global pose (`DockQ ~0.005`) |
| `T07` | `21CB` | 1970 | `PROVEN_ACTIVE` | `A:P, B:R` (`AB`) | `0/0/0` | `0/0/0` (`0.008 / None`) | `0/0/0` (`None / None`; `s0=0.145/0.134`) | `M1` lifts `s0` `0.009->0.145` (`+0.136`), still `<0.23` & `J=0` |
| `T08` | `9M7U` | 1230 | `PROVEN_ACTIVE` | `A:P, B:R, C:P, D:P` (`BC,BD`) | `0/0/?` | `1/?/?` *(worker bug)* | `1/?/?` *(worker bug)* | **100% blind** (`B:RNA < C,D:PROT` dict-order bug) |
| `T09` | `9UJU` | 361 | `PROVEN_ACTIVE` | `A:R, B:P, C:P` (`AB`) | `1/?/?` | `1/?/?` *(worker bug)* | `1/?/?` *(worker bug)* | **100% blind** (`A:RNA < B:PROT` dict-order bug) |
| `T10` | `9YM9` | 915 | `PROVEN_INACTIVE` | `A:P, B:R, C:R` (`AB,AC`) | `0/0/1` | **`1/1/1` (`0.366 / 0.376`)** | **`1/1/1` (`0.366 / 0.376`)** | `LocalRel` rescues `Y_prim: 0->1` (`DockQ ~0.37–0.41`) |
| `T11` | `9LV7` | 706 | `PROVEN_ACTIVE` | `A:R, B:P` (`AB`) | `0/0/?` | `1/?/?` *(worker bug)* | `1/?/?` *(worker bug)* | **100% blind** (`A:RNA < B:PROT` dict-order bug) |
| `T12` | `9V7X` | 412 | `PROVEN_INACTIVE` | `A:P, B:R, C:P, D:R` (`AB,AD,BC,CD`) | `0/0/?` | `1/?/?` *(worker bug)* | `1/?/?` *(worker bug)* | **100% blind** (`B:RNA < C:PROT` dict-order bug) |

---

## 4. Read-Only Forensic Diagnosis of `T08 / T09 / T11 / T12` (`DELIVERED_EVAL_INCOMPLETE`)

Inspection of frozen `dockq_card6_full_iface_worker_v2.py` (`5bd6799e8d6f3233d28d664e33db8a01bce63424a84fb4e7b8a57fef0c93ccc7`, L168–178) and `DockQ 2.1.3` (`run_on_all_native_interfaces`) reveals a 100% deterministic explanation for ALL 4 missing targets (and 0 false positives across all 12 targets):

1. `discover_expected_native_pr_interfaces_strict` builds `id_map = {c: c for c in n_chains}` in native chain order `['A', 'B', 'C', ...]`, producing `expected_pr_ifaces = ['AB']` (for `T09, T11`), `['BC', 'BD']` (for `T08`), `['AB', 'AD', 'BC', 'CD']` (for `T12`).
2. `_validate_and_enumerate_intraclass_bijections` builds `cm` by iterating `cls_keys = sorted(nat_by_cls.keys())`, where `'PROT:...' < 'RNA:...'` alphabetically! Thus `cm` inserts ALL native `PROT` chains BEFORE ALL native `RNA` chains (e.g., on `T09`: `list(cm.keys()) == ['B', 'C', 'A']`!).
3. `DockQ.run_on_all_native_interfaces` iterates `itertools.combinations(list(chain_map.keys()), 2)` and keys the result dictionary by `"".join(chain_pair)` — returning `"BA"` instead of `"AB"` (and `"CB", "DB"` instead of `"BC", "BD"`)!
4. Line 222 (`if obs_pr != expected_pr_ifaces: continue`) therefore rejected ALL 160 slots of `T08, T09, T11, T12` BEFORE any DockQ score was read or recorded. **Zero DockQ scores on `T08, T09, T11, T12` have ever been computed or viewed.**

### Governance Question for Codex #1 & Codex #2
With `eval_v4` (`14fc0ce3...`) preserved permanently untouched (`0444/0555`), please rule between:
- **Option A**: Close Phase 5 Card #6 strictly on the immutable `eval_v4` receipt (`D = 2/3`), accepting `4/12` missingness from the `dockq_worker_v2` dict-order bug; OR
- **Option B**: Authorize a single zero-network, zero-prediction-change, frozen-reference **forensic addendum** (`dockq_worker_v3` changing ONLY `cm = {c: cm[c] for c in n_chains}` + new non-overwriting output/lock path) explicitly labeled as a **post-bugfix complete-12/12 addendum** alongside the immutable `eval_v4` (`D = 2/3`) receipt so the still-100%-blind targets `T08, T09, T11, T12` are resolved cleanly.
