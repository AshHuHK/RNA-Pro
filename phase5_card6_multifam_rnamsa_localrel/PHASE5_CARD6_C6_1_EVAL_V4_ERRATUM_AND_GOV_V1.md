# Phase 5 Card #6 (`C6-1`) Official `eval_v4` Statistical Erratum & Post-Hoc Addendum Governance Charter (`v1`)

> **Immutability Rule**: Frozen primary evaluation JSON (`14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58`) and frozen `PHASE5_CARD6_C6_1_EVAL_V4_REPORT.md` (`91ad187c47ec73ad8e2b849b264a5a06c530065d394b602f4140d107d736ea83`) are preserved permanently untouched (`0444 0:0`). This standalone frozen erratum records every factual & statistical precision correction identified by Codex #2 (`§169`) and locks the exact reporting charter for any separately authorized Option B post-hoc addendum.

---

## 1. Mandatory Statistical & Numerical Errata to `PHASE5_CARD6_C6_1_EVAL_V4_REPORT.md` (`91ad187c...`)

### 1.1 Exact Unrounded Target Values (`T02, T03, T07, T10`)
- **`T02 (21WE)` (L109)**: Both `M0_LREL` and `M1_LREL` select `u:s4` with exact unrounded `PR-DockQ = 0.22979532047615617 < 0.23` (**`DELIVERED_FAIL`**) and `v:s2` with `0.20906662047368071 < 0.23` (**`DELIVERED_FAIL`**). The prose note `"u passes 0.230"` in L109 was an erroneous rounding artifact and is formally corrected to **`DELIVERED_FAIL` on both `u` (`0.229795`) and `v` (`0.209067`)**. Target-level `Y_prim = 0` and all primary/secondary statistical tables in `14fc0ce3...` were already computed from exact unrounded floats and are 100% unchanged.
- **`T03 (9LKJ)` (L110)**: On set `u`, `M0_LREL -> M1_LREL` switches selected slot `s1 -> s3` (`0.293244... -> 0.303640...`), exact difference **`+0.0103962`** (not derived by subtracting 3-decimal rounded strings).
- **`T07 (21CB)` (L114)**: Exact slot-matched `M0 -> M1` DockQ transitions are **`u:s0: 0.008129 -> 0.144609`** and **`v:s0: 0.008634 -> 0.133743`** (both still `< 0.23`, `Y_prim = 0`, `J = 0`).
- **`T10 (9YM9)` (L117)**: Exact selected `u:s4` `PR-DockQ = 0.3654795353` (passing `>= 0.23` along with `v:s2 = 0.3759...`).

### 1.2 Explicit Three-Way (`Known-Pass / Known-Fail / Unknown`) Endpoint Accounting & Secondary Caveat
- **`Y_prim` (`known-pass / known-fail / unknown` of `N = 12`)**:
  - `M0_RAW`: **`0 / 11 / 1`** (ONLY `T09` is unknown; `T08, T11, T12` are **known `0`** via `J = 0` geometric infeasibility — 160 incomplete PR-DockQ slots do NOT imply all 4 targets are unknown for `Y_prim` in `RAW`!).
  - `M1_RAW`: **`0 / 11 / 1`** (same exact breakdown).
  - `M0_LREL`: **`2 / 6 / 4`** (`T03, T10` pass; `T01, T02, T04, T05, T06, T07` fail; `T08, T09, T11, T12` unknown).
  - `M1_LREL`: **`2 / 6 / 4`** (same exact breakdown).
- **`Y_raw` (`known-pass / known-fail / unknown` of `N = 12`)**: All 4 arms = **`2 / 6 / 4`**.
- **Strict Scope of `LREL vs RAW` Positive Lower Bound (`[+1/12, +1/2]`)**: The strictly positive admissible lower bound `+1/12` applies **strictly to the delivery-coupled secondary endpoint `Y_prim` on this finite `N = 12` cohort**. Because `T03` and `T10` already achieved `Y_raw = 1` in `RAW`, this gain reflects feasibility-delivery rescue (`J: 0 -> 1`) and **cannot** be attributed to same-slot coordinate-accuracy improvement.
- **Regression Monitoring Alarms (`R1–R4`)**: Both `M0_LREL vs M0_RAW` and `M1_LREL vs M1_RAW` remain **`INDETERMINATE_DUE_TO_MISSINGNESS`** across `R1–R4` (`INDETERMINATE_IS_NOT_PASS`; zero non-inferiority claim). Specifically, for `R2`, only `T09` retains `1 -> 0` uncertainty; for `R4`, the 120-slot cohort admissible bounds match `CE = TE` and **cannot** be replaced by the 80-slot valid-only mean.

### 1.3 Explicit Continuous Metric Valid-Pair Denominators & Tolerance (`1e-6`)
- All continuous deltas in Section 2.5 report **valid-pair means only**, with improved/worsened counts defined at strict `±1e-6` tolerance:
  - `G_active = 6` descriptive `M1_LREL - M0_LREL` DockQ mean `+0.01468` covers **`30/60` valid slots** from `T01, T03, T07` ONLY (`T08, T09, T11` have `0/30` valid slots).
  - Full-slot (`N = 12`) base-pair F1 covers **`60/120` intrachain** and **`10/120` interchain** (`G_active = 6` interchain is **`0/60` undefined**).
  - Fixed `same_raw_top1` (`2N = 24` sets) valid denominators: **`24/24`** geometric feasibility, **`16/24`** `PR-DockQ` & protein `lDDT`, **`14/24`** RNA `lDDT` / `RMSD` / `TM-score`, **`12/24`** intrachain BP F1, and **`2/24`** interchain BP F1.

### 1.4 Retraction of `"100% Blind"` / `"Never Computed or Viewed"` Wording (L115–119, L130, L135)
- The phrases `"100% blind"` and `"Zero DockQ scores on T08, T09, T11, T12 have ever been computed or viewed"` in `91ad187c...` are **formally retracted**.
- Because frozen `dockq_card6_full_iface_worker_v2.py` (`5bd6799e...`) invokes `run_on_all_native_interfaces` at L233 BEFORE key comparison (L241–242) and aggregation (L246), the strictly evidence-bounded factual statement is ONLY:
  > **None of the 4 targets (`T08, T09, T11, T12`, 40 slots each) produced a valid complete PR-DockQ in the official frozen `eval_v4` receipt (`pr_dockq_equal = null`, `pr_interfaces = {}`). The `dict` insertion-order mechanism (`PROT` before `RNA`) is compatible with the recorded failure pattern, does NOT prove internal non-computation or non-observation, and does NOT guarantee that all 4 targets will yield complete valid PR-DockQ after fixing key order.**
- Full prior-contact history (`eval_v3` preflight `92d2e243...`, `eval_v3` Phase-A halt on `T06` `c2e245bd...` with `refs_v3_root`, and `eval_v4` timeline `2026-12-31T07:28:54Z–07:42:00Z`) remains permanently disclosed.

---

## 2. Locked Governance Charter for Any Separately Authorized Option B Post-Hoc Bugfix Addendum

Adopting Codex #2 `§169` in full (subject to separate Codex #1 engineering review & authorization):
1. **Permanent Primary Record (`Option A`)**: Frozen `eval_v4` (`14fc0ce3...`, `M1_LREL vs M0_LREL`: `D = 2/3, A = 0, A/D = 0, [-1/3, +1/3]`) remains **permanently** the original locked primary evaluation record and is NEVER replaced, overwritten, or merged with any subsequent run as a single unsealing.
2. **Strict Post-Hoc Label**: Any separately authorized Option B execution is labeled explicitly as a **post-hoc evaluator-bugfix addendum proposed after observing partial `eval_v4` results and missingness patterns** — NEVER as a fresh blind verification or reset primary analysis.
3. **Pre-Visibility Lock & Zero-Discrepancy Reconciliation**: Before any new Option B outputs become visible, lock:
   - Exact single-line worker key-order scope (`cm` ordered by `n_chains`), evaluated over **ALL `12` targets × 4 arms × all `480` slots** using the identical frozen predictions (`live_gate3b_c6_1_blind_v4_out/`, `4d5c6c79...`), identical frozen references (`live_gate3c_c6_1_refs_v4_root/`, zero network), identical selection rule, `0.23` threshold, `1/12` weights, and missingness rules, into new non-overwriting output/lock paths;
   - Mandatory exact reconciliation of all **`8` existing targets (`320` valid slots)**, all blind slot selections, and all `J` outcomes against `eval_v4` (`14fc0ce3...`) — any unexpected discrepancy halts and is disclosed before any joint interpretation;
   - Zero cherry-picking on `T08, T09, T11, T12` (any still-incomplete slots remain governed by original missingness rules); full 9-cell counts, admissible bounds, `R1–R4` alarms, and explicit `A` vs `B` deltas reported regardless of direction.
