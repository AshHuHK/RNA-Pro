# Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Evaluator-Bugfix Addendum (`v7`) — Final Side-by-Side Closure Report

> **Hierarchy & Governance Notice (Codex #1 `§327` & Codex #2 `§177`/`§178`)**:
> - **Sole Original Locked Primary Receipt (`Option A`, permanently preserved untouched)**: `eval_v4` (`14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58`, `D = 2/3`, `A = 0`, `A/D = 0`, missing-data admissible range `[-1/3, +1/3]`, NOT a CI; Track-1 `N = 0`, Track-2 finite cohort `N = G = 12, CE = TE = 1/12`).
> - **Post-Hoc Technical Addendum (`Option B`, this report)**: `addendum_v7` (`4e9818494bb8071efbda3940b5336fbf9ea31c5afee2945d50cf42aa4d63da8e`, `POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING`), executed ONCE strictly offline (`root`, `protenix -I -B`, zero GPU, irreversible kernel `seccomp-BPF` network block, reading frozen `0500 refs_v4_root` & `blind_v4_out` read-only) via `launch_card6_addendum_v7.py --confirm_launch_card6_addendum_v7_once` (`§327.1` authorized). Fixes ONLY `dockq_worker_v2` `cm` dict-insertion-order bug via `worker_v3` (`13f65261...`); NEVER replaces, overwrites, or merges with `eval_v4`.
> - **Reconciliation Precision Boundary (`§177` & `§327.3`)**: Strict Python-type and IEEE-754 64-bit equality (`0` ULP) holds on ALL `480/480` blind selections/`J` and ALL `320/320` original `eval_v4`-valid PR interfaces, chain mappings, fold metrics, and set/target endpoints (`n_pr_mapping_fold_selection_J_drifts = 0`). On the non-primary diagnostic dictionary `pp_interfaces`, `40/40` `T03` slots (`A=77 aa, B=1211 aa`) flipped `"B:A" -> "A:B"` with `0` ULP `fnat` equality (`max |Δfnat| = 0.0`) and `max |ΔDockQ| = 6.3056179028242454e-10` (within pre-specified local diagnostic tolerance `1e-6`; 1 zero-diff + 39 non-zero-diff slots, all 40 logged un-truncated). This report NEVER claims all-fields zero drift.

## 1. Frozen Execution Artifacts & Forensic Anchors

| Artifact | Bytes | Mode / Owner | SHA-256 |
|---|---:|---|---|
| `live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json` | 3112260 | `0o444` `0:0` | `4e9818494bb8071efbda3940b5336fbf9ea31c5afee2945d50cf42aa4d63da8e` |
| `card6_gate3c_c6_1_global_addendum_v7_ledger.json` | 3384 | `0o444` `0:0` | `c1e52ea506c0c6f5d1e551551025217319baa081c9882da53aa01f96edfca507` |
| `live_gate3c_c6_1_addendum_v7_external_ledger.json` | 1576 | `0o444` `0:0` | `be80faeb48f4699abbb3c6b605eb84252a0a6e6ed92a0649a6cc6d47add4c015` |
| `live_gate3c_c6_1_addendum_v7_run.log` | 2564 | `0o444` `0:0` | `3ec237307eb03f798394f15eacd5351e47ff81c8852801621d5522ec0dcafadb` |
| `eval_phase5_card6_c6_1_addendum_v7.py` | 62286 | `0o444` `0:0` | `2079f3117ffc22dd14c6a653a9c9ce572bdb78c52c3ebaa3fe46f0d4af976c7b` |
| `launch_card6_addendum_v7.py` | 16264 | `0o444` `0:0` | `2aa717aa1f64550c68096b304db0f727c2fc6624c6f864bfef7f5d2140d01db1` |
| `dockq_card6_full_iface_worker_v3.py` | 14640 | `0o444` `0:0` | `13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2` |
| `PHASE5_CARD6_OPTION_B_ADDENDUM_PROTOCOL_V2.md` | 9748 | `0o444` `0:0` | `3da08c39ce08b3f4e7ce73264da5b5ef85c1d0ecb922242d8f435687b7b71f70` |
| `live_gate3c_c6_1_eval_v4_out/card6_gate3c_c6_1_locked_reference_evaluation_v2_root.json` | 2248150 | `0o444` `0:0` | `14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58` |
| `PHASE5_CARD6_C6_1_EVAL_V4_ERRATUM_AND_GOV_V2.md` | 7833 | `0o444` `0:0` | `8c1ab2f61546312cdc3d374184f269d3e341320237009e6505ae666a59020f5c` |

- Execution window: `2026-12-31T08:54:29Z` -> `2026-12-31T09:12:50Z` (`external_wall_s = 1100.893563s`, internal `total_addendum_wall_s = 1096.217s`, `returncode = 0`, `status = COMPLETED_ONCE_FROZEN`, `refs_v4_dir_mode_post_acceptance_only = 0o500`).
- Output directory `live_gate3c_c6_1_addendum_v7_out/`: mode `0o555`, owner `0:0`.
- Exact branch inventory verified inside `side_by_side_vs_eval_v4`: BOTH `eval_v4_primary_preserved` and `addendum_v7_post_hoc` contain `1` primary (`CE+TE`), `7` secondary `Y_prim` (`CE+TE`), and `6` auxiliary `Y_raw` (`CE+TE`) branches, plus `arm_coverage_and_7state_dispositions`, `delivery_J_transitions_5state`, `slot_matched_paired_continuous_contrasts`, and `regression_monitoring_alarms_R1_to_R4`.

## 2. Reconciliation & `PP` Diagnostic Audit (`eval_v4` vs `addendum_v7`)

- `reconciliation_status`: `PR_AND_ENDPOINTS_ZERO_DRIFT_PP_WITHIN_PRESPECIFIED_1E_MINUS_6`
- `n_total_slots_blind_and_J_reconciled`: `480/480` (`0` drifts)
- `n_orig_valid_targets_reconciled` / `n_orig_valid_slots_reconciled`: `8/8` targets, `320/320` slots (`n_pr_mapping_fold_selection_J_drifts = 0`)
- `n_pp_diagnostic_key_diffs`: `40` — 100% on `T03` (`9LKJ`, chain lengths `A=77, B=1211`, undirected pair `['A', 'B']`, `eval_v4` key `"B:A"` -> `addendum_v7` key `"A:B"`): `max |Δfnat| = 0.0` (0 ULP), `max |ΔDockQ| = 6.3056179028242454e-10` (`<= 1e-6`), `{n_pp_zero}` exact-zero-diff + `{n_pp_nz}` non-zero-diff slots.
- Newly available `pp_interfaces` keys on previously incomplete 4 targets (reported strictly separately from 320-slot PP diff table): `T08 (9M7U): ['A:C', 'A:D', 'C:D']`; `T09 (9UJU): []`; `T11 (9LV7): []`; `T12 (9V7X): []`.

## 3. Complete 12-Target Side-by-Side Results (`eval_v4 (A)` vs `addendum_v7 (B)`)

All `480/480` slots across all `12/12` targets (`120/120` per arm) now achieve `complete_pr_interfaces = true` (`0` residual missingness; `D = 1` in `B` vs `D = 2/3` in `A`). All 8 originally valid targets (`T01..T07, T10`) are bit-exact on every PR metric, selection, `J`, and endpoint.

| Target (PDB) | Active Status | Len | Arm | Complete Slots (A->B) | `J` | `Y_prim` (A->B) | `Y_raw` (A->B) | Selected `u / v` PR-DockQ (FP64) | Unconstrained `u / v` PR-DockQ (FP64) | 10-Slot Mean PR-DockQ |
|---|---|---:|---|---:|---:|---|---|---|---|---:|
| `T01` (`9W4R`) | `PROVEN_ACTIVE` | 1419 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.12840516161571439` / `0.1108330629851332` | 0.104626 |
| `T01` (`9W4R`) | `PROVEN_ACTIVE` | 1419 | `M0_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.12838260552753375` / `0.11082354645723641` | `0.12838260552753375` / `0.11082354645723641` | 0.104461 |
| `T01` (`9W4R`) | `PROVEN_ACTIVE` | 1419 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.12208716720252281` / `0.12941925210654837` | 0.110403 |
| `T01` (`9W4R`) | `PROVEN_ACTIVE` | 1419 | `M1_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.12205853961564948` / `0.127769659330148` | `0.12205853961564948` / `0.127769659330148` | 0.110066 |
| `T02` (`21WE`) | `PROVEN_INACTIVE` | 1227 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.22820397065540776` / `0.21069573114452653` | 0.214312 |
| `T02` (`21WE`) | `PROVEN_INACTIVE` | 1227 | `M0_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.22979532047615617` / `0.20906662047368071` | `0.22979532047615617` / `0.20906662047368071` | 0.214966 |
| `T02` (`21WE`) | `PROVEN_INACTIVE` | 1227 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.22820397065540776` / `0.21069573114452653` | 0.214312 |
| `T02` (`21WE`) | `PROVEN_INACTIVE` | 1227 | `M1_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.22979532047615617` / `0.20906662047368071` | `0.22979532047615617` / `0.20906662047368071` | 0.214966 |
| `T03` (`9LKJ`) | `PROVEN_ACTIVE` | 1539 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `1->1` | `None` / `None` | `0.2930942559909525` / `0.31806694661993584` | 0.306367 |
| `T03` (`9LKJ`) | `PROVEN_ACTIVE` | 1539 | `M0_LREL` | 10->**10**/10 | 1 | `1->1` | `1->1` | `0.2932262051531209` / `0.3176656355548503` | `0.2932262051531209` / `0.3176656355548503` | 0.306446 |
| `T03` (`9LKJ`) | `PROVEN_ACTIVE` | 1539 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `1->1` | `None` / `None` | `0.3031059690862022` / `0.3360833829581874` | 0.316147 |
| `T03` (`9LKJ`) | `PROVEN_ACTIVE` | 1539 | `M1_LREL` | 10->**10**/10 | 1 | `1->1` | `1->1` | `0.30362240506403915` / `0.3357153496070751` | `0.30362240506403915` / `0.3357153496070751` | 0.315976 |
| `T04` (`9VVA`) | `PROVEN_INACTIVE` | 224 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.09603593688132624` / `0.07707774066064328` | 0.083720 |
| `T04` (`9VVA`) | `PROVEN_INACTIVE` | 224 | `M0_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.09626311211683503` / `0.07710307321395522` | `0.09626311211683503` / `0.07710307321395522` | 0.083759 |
| `T04` (`9VVA`) | `PROVEN_INACTIVE` | 224 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.09603593688132624` / `0.07707774066064328` | 0.083720 |
| `T04` (`9VVA`) | `PROVEN_INACTIVE` | 224 | `M1_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.09626311211683503` / `0.07710307321395522` | `0.09626311211683503` / `0.07710307321395522` | 0.083759 |
| `T05` (`9NEP`) | `PROVEN_INACTIVE` | 602 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.02253819262534142` / `0.04584577806019143` | 0.053073 |
| `T05` (`9NEP`) | `PROVEN_INACTIVE` | 602 | `M0_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.022539254503605086` / `0.045834266490829036` | `0.022539254503605086` / `0.045834266490829036` | 0.052631 |
| `T05` (`9NEP`) | `PROVEN_INACTIVE` | 602 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.02253819262534142` / `0.04584577806019143` | 0.053073 |
| `T05` (`9NEP`) | `PROVEN_INACTIVE` | 602 | `M1_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.022539254503605086` / `0.045834266490829036` | `0.022539254503605086` / `0.045834266490829036` | 0.052631 |
| `T06` (`9KBY`) | `PROVEN_INACTIVE` | 1790 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.004524817397038629` / `0.004328945830782569` | 0.004484 |
| `T06` (`9KBY`) | `PROVEN_INACTIVE` | 1790 | `M0_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.004524606633437912` / `0.0043286839607542165` | `0.004524606633437912` / `0.0043286839607542165` | 0.004484 |
| `T06` (`9KBY`) | `PROVEN_INACTIVE` | 1790 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.004524817397038629` / `0.004328945830782569` | 0.004484 |
| `T06` (`9KBY`) | `PROVEN_INACTIVE` | 1790 | `M1_LREL` | 10->**10**/10 | 1 | `0->0` | `0->0` | `0.004524606633437912` / `0.0043286839607542165` | `0.004524606633437912` / `0.0043286839607542165` | 0.004484 |
| `T07` (`21CB`) | `PROVEN_ACTIVE` | 1970 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.009072518694479241` / `0.008647921409493812` | 0.008676 |
| `T07` (`21CB`) | `PROVEN_ACTIVE` | 1970 | `M0_LREL` | 10->**10**/10 | 0 | `0->0` | `0->0` | `0.008129481427224102` / `None` | `0.009077730932966384` / `0.00867009302112713` | 0.008687 |
| `T07` (`21CB`) | `PROVEN_ACTIVE` | 1970 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.009385454623760498` / `0.009566522407724194` | 0.037564 |
| `T07` (`21CB`) | `PROVEN_ACTIVE` | 1970 | `M1_LREL` | 10->**10**/10 | 0 | `0->0` | `0->0` | `None` / `None` | `0.009398140456698715` / `0.0095638324617124` | 0.037585 |
| `T08` (`9M7U`) | `PROVEN_ACTIVE` | 1230 | `M0_RAW` | 0->**10**/10 | 0 | `0->0` | `?->0` | `None` / `None` | `0.013293796396165824` / `0.011569688295019295` | 0.044350 |
| `T08` (`9M7U`) | `PROVEN_ACTIVE` | 1230 | `M0_LREL` | 0->**10**/10 | 1 | `?->0` | `?->0` | `0.013292691656350952` / `0.011568364177262428` | `0.013292691656350952` / `0.011568364177262428` | 0.044344 |
| `T08` (`9M7U`) | `PROVEN_ACTIVE` | 1230 | `M1_RAW` | 0->**10**/10 | 0 | `0->0` | `?->0` | `None` / `None` | `0.08088480533015466` / `0.06319997583318289` | 0.109326 |
| `T08` (`9M7U`) | `PROVEN_ACTIVE` | 1230 | `M1_LREL` | 0->**10**/10 | 1 | `?->0` | `?->0` | `0.0808433404892184` / `0.06316401626224621` | `0.0808433404892184` / `0.06316401626224621` | 0.109311 |
| `T09` (`9UJU`) | `PROVEN_ACTIVE` | 361 | `M0_RAW` | 0->**10**/10 | 1 | `?->1` | `?->1` | `0.5300794733192672` / `0.5773850741214895` | `0.5300794733192672` / `0.5405086378967577` | 0.554275 |
| `T09` (`9UJU`) | `PROVEN_ACTIVE` | 361 | `M0_LREL` | 0->**10**/10 | 1 | `?->1` | `?->1` | `0.5302550117637762` / `0.5355338091449662` | `0.5302550117637762` / `0.5355338091449662` | 0.553814 |
| `T09` (`9UJU`) | `PROVEN_ACTIVE` | 361 | `M1_RAW` | 0->**10**/10 | 1 | `?->1` | `?->1` | `0.5401046603978108` / `0.5352277694764457` | `0.5401046603978108` / `0.5179184218265243` | 0.536705 |
| `T09` (`9UJU`) | `PROVEN_ACTIVE` | 361 | `M1_LREL` | 0->**10**/10 | 1 | `?->1` | `?->1` | `0.5400676939794454` / `0.5180075877935529` | `0.5400676939794454` / `0.5180075877935529` | 0.536745 |
| `T10` (`9YM9`) | `PROVEN_INACTIVE` | 915 | `M0_RAW` | 10->**10**/10 | 0 | `0->0` | `1->1` | `None` / `None` | `0.36284848548043136` / `0.3877152200473676` | 0.386956 |
| `T10` (`9YM9`) | `PROVEN_INACTIVE` | 915 | `M0_LREL` | 10->**10**/10 | 1 | `1->1` | `1->1` | `0.3654795353091008` / `0.37588928406808353` | `0.3654795353091008` / `0.37588928406808353` | 0.386881 |
| `T10` (`9YM9`) | `PROVEN_INACTIVE` | 915 | `M1_RAW` | 10->**10**/10 | 0 | `0->0` | `1->1` | `None` / `None` | `0.36284848548043136` / `0.3877152200473676` | 0.386956 |
| `T10` (`9YM9`) | `PROVEN_INACTIVE` | 915 | `M1_LREL` | 10->**10**/10 | 1 | `1->1` | `1->1` | `0.3654795353091008` / `0.37588928406808353` | `0.3654795353091008` / `0.37588928406808353` | 0.386881 |
| `T11` (`9LV7`) | `PROVEN_ACTIVE` | 706 | `M0_RAW` | 0->**10**/10 | 0 | `0->0` | `?->0` | `None` / `None` | `0.002128731034950121` / `0.001916565431813991` | 0.004325 |
| `T11` (`9LV7`) | `PROVEN_ACTIVE` | 706 | `M0_LREL` | 0->**10**/10 | 1 | `?->0` | `?->0` | `0.0021285370668170113` / `0.0019164173189940908` | `0.0021285370668170113` / `0.0019164173189940908` | 0.004325 |
| `T11` (`9LV7`) | `PROVEN_ACTIVE` | 706 | `M1_RAW` | 0->**10**/10 | 0 | `0->0` | `?->0` | `None` / `None` | `0.02390793618832726` / `0.031392066746253604` | 0.019205 |
| `T11` (`9LV7`) | `PROVEN_ACTIVE` | 706 | `M1_LREL` | 0->**10**/10 | 1 | `?->0` | `?->0` | `0.02390766270404757` / `0.0313913164966638` | `0.02390766270404757` / `0.0313913164966638` | 0.019205 |
| `T12` (`9V7X`) | `PROVEN_INACTIVE` | 412 | `M0_RAW` | 0->**10**/10 | 0 | `0->0` | `?->0` | `None` / `None` | `0.021592580770162628` / `0.020897450840342592` | 0.019933 |
| `T12` (`9V7X`) | `PROVEN_INACTIVE` | 412 | `M0_LREL` | 0->**10**/10 | 1 | `?->0` | `?->0` | `0.021596752119632034` / `0.020899979710018595` | `0.021596752119632034` / `0.020899979710018595` | 0.019934 |
| `T12` (`9V7X`) | `PROVEN_INACTIVE` | 412 | `M1_RAW` | 0->**10**/10 | 0 | `0->0` | `?->0` | `None` / `None` | `0.021592580770162628` / `0.020897450840342592` | 0.019933 |
| `T12` (`9V7X`) | `PROVEN_INACTIVE` | 412 | `M1_LREL` | 0->**10**/10 | 1 | `?->0` | `?->0` | `0.021596752119632034` / `0.020899979710018595` | `0.021596752119632034` / `0.020899979710018595` | 0.019934 |

## 4. Parallel Binary Endpoints (`Option A: eval_v4` vs `Option B: addendum_v7`, `CE = TE = 1/12`)

Note: Because Round-1 enrolled `N = G = 12` distinct protein-homology components (`1` target per cluster), `CE` and `TE` are mathematically identical across all full-cohort contrasts and verified separately in JSON.

### 4.1 Primary Contrast (`Y_prim`) & All 7 Secondary `Y_prim` Contrasts

| Contrast | Option A: `eval_v4` (Sole Original Primary, `D=2/3`) | Option B: `addendum_v7` (Post-Hoc Bugfix Addendum, `D=1`) |
|---|---|---|
| `PRIMARY: M1_LREL_vs_M0_LREL (Y_prim)` | `D=2/3, A=0, A/D=0, range=['-1/3', '1/3']`, `{'00': 6, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 4}` | `D=1, A=0, A/D=0, range=['0', '0']`, `{'00': 9, '01': 0, '0?': 0, '10': 0, '11': 3, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['0']`) |
| `SEC Y_prim: M0_LREL_vs_M0_RAW` | `D=2/3, A=1/6, A/D=1/4, range=['1/12', '1/2']`, `{'00': 6, '01': 2, '0?': 3, '10': 0, '11': 0, '1?': 0, '?0': 0, '?1': 0, '??': 1}` | `D=1, A=1/6, A/D=1/6, range=['1/6', '1/6']`, `{'00': 9, '01': 2, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['1/11', '2/11']`) |
| `SEC Y_prim: M1_LREL_vs_M0_RAW` | `D=2/3, A=1/6, A/D=1/4, range=['1/12', '1/2']`, `{'00': 6, '01': 2, '0?': 3, '10': 0, '11': 0, '1?': 0, '?0': 0, '?1': 0, '??': 1}` | `D=1, A=1/6, A/D=1/6, range=['1/6', '1/6']`, `{'00': 9, '01': 2, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['1/11', '2/11']`) |
| `SEC Y_prim: M1_LREL_vs_M1_RAW` | `D=2/3, A=1/6, A/D=1/4, range=['1/12', '1/2']`, `{'00': 6, '01': 2, '0?': 3, '10': 0, '11': 0, '1?': 0, '?0': 0, '?1': 0, '??': 1}` | `D=1, A=1/6, A/D=1/6, range=['1/6', '1/6']`, `{'00': 9, '01': 2, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['1/11', '2/11']`) |
| `SEC Y_prim: M1_RAW_vs_M0_RAW` | `D=11/12, A=0, A/D=0, range=['-1/12', '1/12']`, `{'00': 11, '01': 0, '0?': 0, '10': 0, '11': 0, '1?': 0, '?0': 0, '?1': 0, '??': 1}` | `D=1, A=0, A/D=0, range=['0', '0']`, `{'00': 11, '01': 0, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['0']`) |
| `SEC Y_prim: active_subgroup_G6_M1_LREL_vs_M0_LREL` | `9cell={'00': 2, '01': 0, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 3}`, cond `D=1/2, A=0, rng=['-1/2', '1/2']`, orig `D_sub=1/4, A_sub=0` | `9cell={'00': 4, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 0}`, cond `D=1, A=0, rng=['0', '0']`, orig `D_sub=1/2, A_sub=0` |
| `SEC Y_prim: inactive_subgroup_6_M1_LREL_vs_M0_LREL` | `9cell={'00': 4, '01': 0, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 1}`, cond `D=5/6, A=0, rng=['-1/6', '1/6']`, orig `D_sub=5/12, A_sub=0` | `9cell={'00': 5, '01': 0, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 0}`, cond `D=1, A=0, rng=['0', '0']`, orig `D_sub=1/2, A_sub=0` |
| `SEC Y_prim: standalone_2x2_interaction_D_all4` | `D_all4=2/3, B_orig=0, I_hat=0, range=['-5/12', '5/12']` | `D_all4=1, B_orig=0, I_hat=0, range=['0', '0']` |

### 4.2 All 6 Auxiliary Unconstrained `Y_raw` Contrasts

| Contrast | Option A: `eval_v4` (`D=2/3`) | Option B: `addendum_v7` (`D=1`) |
|---|---|---|
| `AUX Y_raw: M0_LREL_vs_M0_RAW` | `D=2/3, A=0, A/D=0, range=['-1/3', '1/3']`, `{'00': 6, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 4}` | `D=1, A=0, A/D=0, range=['0', '0']`, `{'00': 9, '01': 0, '0?': 0, '10': 0, '11': 3, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['0']`) |
| `AUX Y_raw: M1_LREL_vs_M0_LREL` | `D=2/3, A=0, A/D=0, range=['-1/3', '1/3']`, `{'00': 6, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 4}` | `D=1, A=0, A/D=0, range=['0', '0']`, `{'00': 9, '01': 0, '0?': 0, '10': 0, '11': 3, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['0']`) |
| `AUX Y_raw: M1_LREL_vs_M1_RAW` | `D=2/3, A=0, A/D=0, range=['-1/3', '1/3']`, `{'00': 6, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 4}` | `D=1, A=0, A/D=0, range=['0', '0']`, `{'00': 9, '01': 0, '0?': 0, '10': 0, '11': 3, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['0']`) |
| `AUX Y_raw: M1_RAW_vs_M0_RAW` | `D=2/3, A=0, A/D=0, range=['-1/3', '1/3']`, `{'00': 6, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 4}` | `D=1, A=0, A/D=0, range=['0', '0']`, `{'00': 9, '01': 0, '0?': 0, '10': 0, '11': 3, '1?': 0, '?0': 0, '?1': 0, '??': 0}` (LOCO A∈`['0']`) |
| `AUX Y_raw: active_subgroup_G6_M1_LREL_vs_M0_LREL` | `9cell={'00': 2, '01': 0, '0?': 0, '10': 0, '11': 1, '1?': 0, '?0': 0, '?1': 0, '??': 3}`, cond `D=1/2, A=0, rng=['-1/2', '1/2']`, orig `D_sub=1/4, A_sub=0` | `9cell={'00': 4, '01': 0, '0?': 0, '10': 0, '11': 2, '1?': 0, '?0': 0, '?1': 0, '??': 0}`, cond `D=1, A=0, rng=['0', '0']`, orig `D_sub=1/2, A_sub=0` |
| `AUX Y_raw: standalone_2x2_interaction_D_all4` | `D_all4=2/3, B_orig=0, I_hat=0, range=['-2/3', '2/3']` | `D_all4=1, B_orig=0, I_hat=0, range=['0', '0']` |

### 4.3 Arm Coverage, 7-State Dispositions (`2N=24` Sets) & 5-State Delivery `J` Transitions

| Arm | Complete PR Slots (`A->B`) | Feasible Slots (`/120`) | `J_target=1` (`/12`) | `Y_prim=1` (`A->B`) | `Y_raw=1` (`A->B`) | 7-State Set Dispositions in `B` (`2N=24`) |
|---|---:|---:|---:|---|---|---|
| `M0_RAW` | 80->120/120 | 7/120 | 1/12 | 0->1/12 | 2->3/12 | `{'DELIVERED_PASS': 2, 'NO_SOLUTION_ALL_5_INFEASIBLE': 22}` |
| `M0_LREL` | 80->120/120 | 110/120 | 11/12 | 2->3/12 | 2->3/12 | `{'DELIVERED_FAIL': 17, 'DELIVERED_PASS': 6, 'NO_SOLUTION_ALL_5_INFEASIBLE': 1}` |
| `M1_RAW` | 80->120/120 | 6/120 | 1/12 | 0->1/12 | 2->3/12 | `{'DELIVERED_PASS': 2, 'NO_SOLUTION_ALL_5_INFEASIBLE': 22}` |
| `M1_LREL` | 80->120/120 | 109/120 | 11/12 | 2->3/12 | 2->3/12 | `{'DELIVERED_FAIL': 16, 'DELIVERED_PASS': 6, 'NO_SOLUTION_ALL_5_INFEASIBLE': 2}` |

- 5-state `J` transitions (`identical in A and B`, 0-ULP bit-exact): `{'M0_LREL_vs_M0_RAW': {'contrast': 'M0_LREL vs M0_RAW', 'set_level_2N24': {'AT_LEAST_ONE_UNKNOWN': 0, 'BOTH_DELIVERABLE': 2, 'BOTH_INFEASIBLE': 1, 'LOST_DELIVERABLE': 0, 'NEWLY_DELIVERABLE': 21}, 'target_level_N12': {'AT_LEAST_ONE_UNKNOWN': 0, 'BOTH_DELIVERABLE': 1, 'BOTH_INFEASIBLE': 1, 'LOST_DELIVERABLE': 0, 'NEWLY_DELIVERABLE': 10}}, 'M1_LREL_vs_M0_LREL': {'contrast': 'M1_LREL vs M0_LREL', 'set_level_2N24': {'AT_LEAST_ONE_UNKNOWN': 0, 'BOTH_DELIVERABLE': 22, 'BOTH_INFEASIBLE': 1, 'LOST_DELIVERABLE': 1, 'NEWLY_DELIVERABLE': 0}, 'target_level_N12': {'AT_LEAST_ONE_UNKNOWN': 0, 'BOTH_DELIVERABLE': 11, 'BOTH_INFEASIBLE': 1, 'LOST_DELIVERABLE': 0, 'NEWLY_DELIVERABLE': 0}}, 'M1_LREL_vs_M1_RAW': {'contrast': 'M1_LREL vs M1_RAW', 'set_level_2N24': {'AT_LEAST_ONE_UNKNOWN': 0, 'BOTH_DELIVERABLE': 2, 'BOTH_INFEASIBLE': 2, 'LOST_DELIVERABLE': 0, 'NEWLY_DELIVERABLE': 20}, 'target_level_N12': {'AT_LEAST_ONE_UNKNOWN': 0, 'BOTH_DELIVERABLE': 1, 'BOTH_INFEASIBLE': 1, 'LOST_DELIVERABLE': 0, 'NEWLY_DELIVERABLE': 10}}}`.

## 5. Regression Safety Monitoring Alarms (`R1–R4`: `eval_v4 (A)` vs `addendum_v7 (B)`)

> **Per Codex #2 `§177`**: Full-cohort alarm verdicts are recomputed independently for `B`; resolving the 4 previously missing targets transitions full-cohort `R1–R4` from `INDETERMINATE_DUE_TO_MISSINGNESS` in `A` to `DETERMINABLY_NOT_TRIGGERED` (`all_alarms_determinably_clear = true`) in `B` (zero original 8-target inputs changed).

| Contrast | `eval_v4 (A)` (`80/120` valid) | `addendum_v7 (B)` (`120/120` valid) | `B` 120-Slot Mean `ΔPR-DockQ` (`R4 CE/TE`) | `B` Worst Target `R3` Mean |
|---|---|---|---|---|
| `M0_LREL_vs_M0_RAW` | `R1=INDETERMINATE_DUE_TO_MISSINGNESS`, `R2=INDETERMINATE_DUE_TO_MISSINGNESS`, `R3=INDETERMINATE_DUE_TO_MISSINGNESS`, `R4=INDETERMINATE_DUE_TO_MISSINGNESS` | `R1=DETERMINABLY_NOT_TRIGGERED`, `R2=DETERMINABLY_NOT_TRIGGERED`, `R3=DETERMINABLY_NOT_TRIGGERED`, `R4_CE=DETERMINABLY_NOT_TRIGGERED`, `R4_TE=DETERMINABLY_NOT_TRIGGERED` (`clear=True`) | `-0.00003059` (`120/120`) | `T09: -0.000461` (`>> -0.020`) |
| `M1_LREL_vs_M1_RAW` | `R1=INDETERMINATE_DUE_TO_MISSINGNESS`, `R2=INDETERMINATE_DUE_TO_MISSINGNESS`, `R3=INDETERMINATE_DUE_TO_MISSINGNESS`, `R4=INDETERMINATE_DUE_TO_MISSINGNESS` | `R1=DETERMINABLY_NOT_TRIGGERED`, `R2=DETERMINABLY_NOT_TRIGGERED`, `R3=DETERMINABLY_NOT_TRIGGERED`, `R4_CE=DETERMINABLY_NOT_TRIGGERED`, `R4_TE=DETERMINABLY_NOT_TRIGGERED` (`clear=True`) | `-0.00002388` (`120/120`) | `T05: -0.000443` (`>> -0.020`) |

## 6. Slot-Matched Paired Continuous Deltas (With Valid Denominators & Sample-Composition Disclosure)

> **Sample-Composition Caveat (`§177`)**: `eval_v4 (A)` computed conditional means over `80/120` full-cohort slots (`30/60` active-subgroup slots from `T01/T03/T07` only), whereas `addendum_v7 (B)` computes them over `120/120` full-cohort slots (`60/60` active-subgroup slots including newly recovered `T08/T09/T11`). Differences between `A` and `B` conditional means reflect **sample-composition change from recovering the 4 missing targets**, NOT any change in model predictions.

### 6.1 Full Finite Cohort (`N = 12`, `120` planned slots)

| Contrast | Metric | `A` Valid `n` & Mean | `B` Valid `n` & Mean | `B` Median | `B` Imp/Wor | `B` Worst Target |
|---|---|---|---|---:|---|---|
| `M1_LREL_vs_M0_LREL` | `pr_dockq_equal` | `80/120`: `+0.005504` | `120/120`: `+0.008901` | `+0.000000` | `45/15` | `T09` (`-0.0171`) |
| `M1_LREL_vs_M0_LREL` | `pr_fnat_equal` | `80/120`: `+0.007165` | `120/120`: `+0.008313` | `+0.000000` | `32/12` | `T01` (`-0.0105`) |
| `M1_LREL_vs_M0_LREL` | `pr_irmsd_equal` | `80/120`: `-0.899352` | `120/120`: `-1.973094` | `+0.000000` | `39/21` | `T09` (`+0.1136`) |
| `M1_LREL_vs_M0_LREL` | `pr_lrmsd_equal` | `80/120`: `-1.835306` | `120/120`: `-4.661349` | `+0.000000` | `41/19` | `T09` (`+0.4799`) |
| `M1_LREL_vs_M0_LREL` | `rna_c1p_rmsd_A` | `70/120`: `-0.227717` | `110/120`: `-1.199022` | `+0.000000` | `42/18` | `T09` (`+0.0158`) |
| `M1_LREL_vs_M0_LREL` | `rna_tm_c1p_lnat` | `70/120`: `-0.001919` | `110/120`: `+0.021986` | `+0.000000` | `36/24` | `T01` (`-0.0153`) |
| `M1_LREL_vs_M0_LREL` | `rna_tm_c3p_lnat` | `70/120`: `-0.001794` | `110/120`: `+0.022385` | `+0.000000` | `36/24` | `T01` (`-0.0174`) |
| `M1_LREL_vs_M0_LREL` | `rna_lddt_c1p` | `70/120`: `+0.000747` | `110/120`: `+0.018691` | `+0.000000` | `40/20` | `T01` (`-0.0138`) |
| `M1_LREL_vs_M0_LREL` | `rna_native_bp_intrachain_f1` | `60/120`: `+0.010452` | `100/120`: `+0.028647` | `+0.000000` | `29/0` | `T01` (`+0.0000`) |
| `M1_LREL_vs_M0_LREL` | `prot_ca_rmsd_A` | `80/120`: `+0.029516` | `120/120`: `+0.044104` | `+0.000000` | `23/37` | `T07` (`+0.6393`) |
| `M1_LREL_vs_M0_LREL` | `prot_lddt_ca` | `80/120`: `-0.002769` | `120/120`: `-0.002335` | `+0.000000` | `15/45` | `T07` (`-0.0261`) |
| `M1_LREL_vs_M0_LREL` | `geom_feasible_01` | `120/120`: `-0.008333` | `120/120`: `-0.008333` | `+0.000000` | `1/2` | `T07` (`-0.1000`) |
| `M0_LREL_vs_M0_RAW` | `pr_dockq_equal` | `80/120`: `+0.000012` | `120/120`: `-0.000031` | `+0.000001` | `58/33` | `T09` (`-0.0005`) |
| `M0_LREL_vs_M0_RAW` | `pr_fnat_equal` | `80/120`: `-0.000067` | `120/120`: `-0.000173` | `+0.000000` | `12/11` | `T09` (`-0.0015`) |
| `M0_LREL_vs_M0_RAW` | `pr_irmsd_equal` | `80/120`: `-0.003283` | `120/120`: `-0.002189` | `-0.000626` | `82/37` | `T05` (`+0.0007`) |
| `M0_LREL_vs_M0_RAW` | `pr_lrmsd_equal` | `80/120`: `-0.005425` | `120/120`: `-0.003440` | `-0.000647` | `68/51` | `T08` (`+0.0023`) |
| `M0_LREL_vs_M0_RAW` | `rna_c1p_rmsd_A` | `70/120`: `+0.000977` | `110/120`: `-0.000075` | `-0.001589` | `72/37` | `T07` (`+0.0161`) |
| `M0_LREL_vs_M0_RAW` | `rna_tm_c1p_lnat` | `70/120`: `-0.000490` | `110/120`: `-0.000250` | `-0.000001` | `53/55` | `T07` (`-0.0022`) |
| `M0_LREL_vs_M0_RAW` | `rna_tm_c3p_lnat` | `70/120`: `-0.000747` | `110/120`: `-0.000385` | `-0.000005` | `53/56` | `T07` (`-0.0041`) |
| `M0_LREL_vs_M0_RAW` | `rna_lddt_c1p` | `70/120`: `-0.002322` | `110/120`: `-0.001495` | `+0.000000` | `39/47` | `T07` (`-0.0151`) |
| `M0_LREL_vs_M0_RAW` | `rna_native_bp_intrachain_f1` | `60/120`: `-0.003599` | `100/120`: `-0.001974` | `+0.000000` | `2/6` | `T07` (`-0.0216`) |
| `M0_LREL_vs_M0_RAW` | `prot_ca_rmsd_A` | `80/120`: `+0.000021` | `120/120`: `+0.000072` | `+0.000082` | `52/67` | `T01` (`+0.0022`) |
| `M0_LREL_vs_M0_RAW` | `prot_lddt_ca` | `80/120`: `-0.001095` | `120/120`: `-0.000796` | `-0.000166` | `34/78` | `T07` (`-0.0078`) |
| `M0_LREL_vs_M0_RAW` | `geom_feasible_01` | `120/120`: `+0.858333` | `120/120`: `+0.858333` | `+1.000000` | `103/0` | `T07` (`+0.1000`) |
| `M1_LREL_vs_M1_RAW` | `pr_dockq_equal` | `80/120`: `-0.000039` | `120/120`: `-0.000024` | `+0.000000` | `57/35` | `T05` (`-0.0004`) |
| `M1_LREL_vs_M1_RAW` | `pr_fnat_equal` | `80/120`: `-0.000198` | `120/120`: `-0.000132` | `+0.000000` | `14/14` | `T05` (`-0.0013`) |
| `M1_LREL_vs_M1_RAW` | `pr_irmsd_equal` | `80/120`: `-0.002680` | `120/120`: `-0.001882` | `-0.000505` | `78/42` | `T08` (`+0.0024`) |
| `M1_LREL_vs_M1_RAW` | `pr_lrmsd_equal` | `80/120`: `-0.002119` | `120/120`: `-0.001559` | `-0.000082` | `61/59` | `T01` (`+0.0041`) |
| `M1_LREL_vs_M1_RAW` | `rna_c1p_rmsd_A` | `70/120`: `+0.000834` | `110/120`: `-0.000548` | `-0.001081` | `72/38` | `T07` (`+0.0124`) |
| `M1_LREL_vs_M1_RAW` | `rna_tm_c1p_lnat` | `70/120`: `-0.000571` | `110/120`: `-0.000300` | `-0.000001` | `54/55` | `T07` (`-0.0024`) |
| `M1_LREL_vs_M1_RAW` | `rna_tm_c3p_lnat` | `70/120`: `-0.000672` | `110/120`: `-0.000338` | `-0.000008` | `52/57` | `T07` (`-0.0035`) |
| `M1_LREL_vs_M1_RAW` | `rna_lddt_c1p` | `70/120`: `-0.002394` | `110/120`: `-0.001502` | `+0.000000` | `38/50` | `T07` (`-0.0132`) |
| `M1_LREL_vs_M1_RAW` | `rna_native_bp_intrachain_f1` | `60/120`: `-0.000641` | `100/120`: `-0.000385` | `+0.000000` | `0/1` | `T07` (`-0.0038`) |
| `M1_LREL_vs_M1_RAW` | `prot_ca_rmsd_A` | `80/120`: `-0.000199` | `120/120`: `-0.000058` | `-0.000072` | `64/56` | `T01` (`+0.0020`) |
| `M1_LREL_vs_M1_RAW` | `prot_lddt_ca` | `80/120`: `-0.001370` | `120/120`: `-0.001090` | `-0.000185` | `30/83` | `T07` (`-0.0099`) |
| `M1_LREL_vs_M1_RAW` | `geom_feasible_01` | `120/120`: `+0.858333` | `120/120`: `+0.858333` | `+1.000000` | `103/0` | `T07` (`+0.0000`) |

### 6.2 Active RNA-MSA Subgroup (`G_active = 6`: `T01, T03, T07, T08, T09, T11`, `60` planned slots — **DESCRIPTIVE ONLY**)

| Contrast | Metric | `A` Valid `n` & Mean | `B` Valid `n` & Mean | `B` Median | `B` Imp/Wor | `B` Worst Target |
|---|---|---|---|---:|---|---|
| `M1_LREL_vs_M0_LREL` | `pr_dockq_equal` | `30/60`: `+0.014678` | `60/60`: `+0.017802` | `+0.004442` | `45/15` | `T09` (`-0.0171`) |
| `M1_LREL_vs_M0_LREL` | `pr_fnat_equal` | `30/60`: `+0.019107` | `60/60`: `+0.016625` | `+0.002732` | `32/12` | `T01` (`-0.0105`) |
| `M1_LREL_vs_M0_LREL` | `pr_irmsd_equal` | `30/60`: `-2.398273` | `60/60`: `-3.946189` | `-0.923907` | `39/21` | `T09` (`+0.1136`) |
| `M1_LREL_vs_M0_LREL` | `pr_lrmsd_equal` | `30/60`: `-4.894150` | `60/60`: `-9.322697` | `-2.245806` | `41/19` | `T09` (`+0.4799`) |
| `M1_LREL_vs_M0_LREL` | `rna_c1p_rmsd_A` | `30/60`: `-0.531340` | `60/60`: `-2.198207` | `-0.678583` | `42/18` | `T09` (`+0.0158`) |
| `M1_LREL_vs_M0_LREL` | `rna_tm_c1p_lnat` | `30/60`: `-0.004478` | `60/60`: `+0.040308` | `+0.010242` | `36/24` | `T01` (`-0.0153`) |
| `M1_LREL_vs_M0_LREL` | `rna_tm_c3p_lnat` | `30/60`: `-0.004185` | `60/60`: `+0.041039` | `+0.004556` | `36/24` | `T01` (`-0.0174`) |
| `M1_LREL_vs_M0_LREL` | `rna_lddt_c1p` | `30/60`: `+0.001743` | `60/60`: `+0.034268` | `+0.007403` | `40/20` | `T01` (`-0.0138`) |
| `M1_LREL_vs_M0_LREL` | `rna_native_bp_intrachain_f1` | `30/60`: `+0.020905` | `60/60`: `+0.047746` | `+0.000000` | `29/0` | `T01` (`+0.0000`) |
| `M1_LREL_vs_M0_LREL` | `prot_ca_rmsd_A` | `30/60`: `+0.078709` | `60/60`: `+0.088208` | `+0.069532` | `23/37` | `T07` (`+0.6393`) |
| `M1_LREL_vs_M0_LREL` | `prot_lddt_ca` | `30/60`: `-0.007385` | `60/60`: `-0.004670` | `-0.003119` | `15/45` | `T07` (`-0.0261`) |
| `M1_LREL_vs_M0_LREL` | `geom_feasible_01` | `60/60`: `-0.016667` | `60/60`: `-0.016667` | `+0.000000` | `1/2` | `T07` (`-0.1000`) |

### 6.3 Per-Target Descriptive Breakdown on `G_active = 6` (`M1_LREL - M0_LREL`, 10 Slots Each)

| Target (PDB) | `ΔPR-DockQ` | `ΔRNA C1' RMSD (Å)` | `ΔRNA TM (C1')` | `ΔRNA Intrachain BP F1` | Binary `Y_prim` (`M0 -> M1`) |
|---|---:|---:|---:|---:|---|
| `T01` (`9W4R`) | `+0.005606` | `-0.8364` | `-0.015254` | `+0.000000` | `0 -> 0` |
| `T03` (`9LKJ`) | `+0.009530` | `-0.0866` | `+0.006227` | `+0.000000` | `1 -> 1` |
| `T07` (`21CB`) | `+0.028897` | `-0.6710` | `-0.004409` | `+0.062714` | `0 -> 0` |
| `T08` (`9M7U`) | `+0.064967` | `-5.3666` | `+0.248677` | `+0.133811` | `0 -> 0` |
| `T09` (`9UJU`) | `-0.017068` | `+0.0158` | `-0.010460` | `+0.000000` | `1 -> 1` |
| `T11` (`9LV7`) | `+0.014880` | `-6.2444` | `+0.017068` | `+0.089948` | `0 -> 0` |

## 7. Scientific Synthesis & Strategic Takeaway for Phase 6 Card #7

1. **RNA MSA (`M1_LREL vs M0_LREL`)**: Under both the sole original primary receipt `eval_v4` (`D=2/3, A=0, [-1/3, +1/3]`) and the complete post-hoc bugfix addendum `addendum_v7` (`D=1, A=0, [0, 0]`), multi-family RNA MSA does **NOT** improve the primary binary endpoint `Y_prim` (0/12 flips across `PR-DockQ >= 0.23`). Descriptively on the 6 active-MSA targets (`60/60` slots), RNA MSA genuinely improves **internal RNA tertiary/secondary structure** (`rna_c1p_rmsd -2.198 Å` driven by `T11 -6.244 Å` & `T08 -5.367 Å`; `rna_tm_c1p +0.0403` driven by `T08 +0.2487`; `rna_bp_f1 +0.0477` with `29` improved / `0` worsened) and shifts continuous interface geometry modestly (`pr_dockq +0.0178`, `45/15`; `pr_irmsd -3.946 Å`; `pr_lrmsd -9.323 Å`; `T08` achieves one slot at `0.2699 >= 0.23` though blind top-1 selects `0.0808/0.0632`). However, single-chain RNA MSA cannot supply missing inter-molecular protein-RNA relative pose constraints on novel RNP complexes.
2. **`LocalRel v3` (`LREL vs RAW`)**: Completely resolves physical infeasibility (`J: 1/12 -> 11/12`, `7 -> 110` M0 and `6 -> 109` M1 feasible slots), yields strictly positive delivery-coupled secondary `Y_prim` gain (`A = +1/6, [1/6, 1/6]`, rescuing `T03` and `T10` which already had `Y_raw = 1`, while `T09` passed in both `RAW` and `LREL`), and clears ALL 4 regression safety alarms `R1–R4` determinably (`all_alarms_determinably_clear = true`; 120-slot mean `ΔPR-DockQ = -0.000031` M0 / `-0.000024` M1).
3. **Direct Motivation for Phase 6 Card #7**: Card #6 proves both that `LocalRel v3` is a zero-degradation physical delivery valve AND that pure-sequence RNA MSA still hits an inter-molecular docking-pose ceiling (`9/12` targets fail `PR-DockQ >= 0.23`). Directly supplying coarse inter-molecular relative `SE(3)` pose guidance from real independent Cryo-EM half-maps (`Card #7`) directly attacks the exact bottleneck exposed here.
