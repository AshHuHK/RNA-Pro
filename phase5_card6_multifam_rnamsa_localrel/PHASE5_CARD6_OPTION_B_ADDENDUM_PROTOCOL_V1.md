# Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Evaluator-Bugfix Addendum Protocol (`v1`)

- **Classification**: **Strictly Post-Hoc Technical Addendum** (`POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING`), proposed AFTER observing partial results & missingness patterns of the sole original pre-locked primary receipt `eval_v4` (`14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58`, `D = 2/3`).
- **Immutability Guarantee**: Frozen `eval_v4` (`14fc0ce3...`), `eval_v4` lock (`a8c76c1c...`), `eval_v4` report (`91ad187c...`), `eval_v4` Erratum `v2` (`8c1ab2f6...`), `eval_v3` halted lock & external ledgers (`c2e245bd...`, `92d2e243...`, `2c14d0b3...`), `dockq_worker_v2` (`5bd6799e...`), `live_gate3b_c6_1_blind_v4_out/` (`4d5c6c79...`), and `live_gate3c_c6_1_refs_v4_root/` (`0500 0:0`) are NEVER modified, overwritten, or merged with this addendum as a single unsealing.

---

## 1. Known Prior `eval_v4` Results (Disclosed Pre-Addendum)

1. **Original Primary Contrast (`M1_LREL vs M0_LREL`, `Y_prim`, `N = G = 12, CE = TE = 1/12`)**: `D = 2/3` (`8/12` determinable: `T01..T07, T10`; `4/12` missing `??`: `T08, T09, T11, T12`), 9-cell `{00:6, 11:2 (T03, T10), ??:4}`, `A = 0, A/D = 0`, missing-data admissible range `[-1/3, +1/3]` (sign undetermined; NOT a CI).
2. **Original Secondary Contrasts (`LREL vs RAW`, `Y_prim`)**: `00:6, 01:2, 0?:3, ??:1`, `D = 2/3, A = +1/6, A/D = +1/4`, range `[+1/12, +1/2]` (finite-cohort delivery-coupled secondary endpoint only; `T03, T10` already had `Y_raw = 1`).
3. **Original Missingness Pattern**: `T08 (9M7U)`, `T09 (9UJU)`, `T11 (9LV7)`, `T12 (9V7X)` (`3` `PROVEN_ACTIVE` + `1` `PROVEN_INACTIVE`, `160` slots total) recorded `pr_dockq_equal = null, pr_interfaces = {}` in `14fc0ce3...`. Read-only code inspection proved frozen `dockq_worker_v2` (`5bd6799e...`) constructed `cm` in `'PROT:' < 'RNA:'` dict insertion order, reversing required PR keys (`AB -> BA`, `BC -> CB`, `BD -> DB`) inside `DockQ.run_on_all_native_interfaces` before key comparison. This protocol makes NO guarantee that all 4 targets will yield valid PR-DockQ after fixing key order, and NEVER describes this addendum as a fresh blind test.

---

## 2. Locked Scope, Single Execution Path & Technical Anchors

### 2.1 Explicit Full-480-Slot Reconciliation Path (Single Path — ZERO Dual-Path Trialing)
- **Chosen Single Path**: Full `12` targets × `4` arms × `10` slots per arm-target = **`480` slots** evaluated ONCE under `dockq_card6_full_iface_worker_v3.py` (`13f65261...`) via `eval_phase5_card6_c6_1_addendum_v5.py` (`2d8d6773...`).
- **Pre-Locked Rationale**: Simultaneously satisfies Codex #2 `§169 #5` / `§173` (full `12 × 4 × 10 = 480` reconciliation) AND Codex #1 `§317.5 #1` (explicit slot-by-slot zero-drift proof over all `8` original valid targets / `320` slots). The alternative 160-slot merge path will NOT be run; there is strictly ONE execution path and ONE execution attempt (`FIXED_GLOBAL_ADDENDUM_V5_LOCK`).

### 2.2 Frozen Code & Offline Synthetic Verification Anchors
| Frozen File (`phase5_card6_multifam_rnamsa_localrel/`) | Bytes | Mode | Full SHA-256 |
| :--- | ---: | :--- | :--- |
| `dockq_card6_full_iface_worker_v3.py` | `14,640` | `0444 0:0` | `13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2` |
| `test_dockq_worker_v3_synth.py` | `20,656` | `0444 0:0` | `d70404b9e0e0971b9110387f1ce027fe5203910393f5f1af40427d5151f339ea` |
| `live_worker_v3_synth_ut_out/card6_dockq_worker_v3_synth_ut_nobody.json` | `1,278` | `0444 65534:65534` (`0555` dir) | `86254a87896e7ade7398b27858dff7c372be1b1b8d1d98d166da1f426afa6aa9` |
| `eval_phase5_card6_c6_1_addendum_v5.py` | `43,526` | `0444 0:0` | `2d8d6773ef36ef89246b05ef707736a6a15a852e58d595a9a416c6d9d96a1b95` |
| `live_addendum_v5_synth_e2e_out/card6_addendum_v5_synth_e2e_test_nobody.json` | `598` | `0444 65534:65534` (`0555` dir) | `b2ee81e5e5c3ffe587e7561346463a9b56b78a19ae5f006816c235a67eb64de2` |
| `PHASE5_CARD6_C6_1_EVAL_V4_ERRATUM_AND_GOV_V2.md` | `7,833` | `0444 0:0` | `8c1ab2f61546312cdc3d374184f269d3e341320237009e6505ae666a59020f5c` |
| Pinned `DockQ/DockQ.py` (`alphalink2_t22`) | — | read-only | `7b9d112c9abd18711de43f1f56145301944460dc59b8bc52853b464cf6d7a887` |

- **Minimal Diff (`worker_v2 -> worker_v3`)**: ONLY reorders each generated `cm` into native `n_chains` iteration order (`cm_ordered = {c: cm[c] for c in n_chains}`) BEFORE invoking `DockQ.run_on_all_native_interfaces`, preserving identical mapping values, candidate order, `<= 120` permutation cap, completeness/finiteness gates, equal-weighted PR-only objective, lexicographic `cm_key` tie-break, and PP isolation.
- **Zero-Network / Zero-GPU Isolation**: `eval_v5_addendum` hard-blocks `socket.socket`, `socket.create_connection`, `urllib.request.urlopen`, disables `fetch_via_clash_proxy`, asserts `CUDA_VISIBLE_DEVICES == ""`, preserves inherited environment proxy variables without modification (strict `AGENTS.md` compliance), exports predictions via `nobody` subprocess, and runs statistical reduction via unmodified frozen `nobody` reducer (`0a5247a7` + `0aa04420`).

---

## 3. Mandatory Reconciliation, PP Diagnostic Scope, Failure & Reporting Rules

1. **Pre-Lock Read-Only Reference Verification**: Before any worker invocation, `eval_v5_addendum` verifies all `17` pinned upstream/v3/v4/worker/DockQ SHA-256 anchors, `eval_v4` lock `state == "COMPLETED_ONCE"`, `live_gate3c_c6_1_refs_v4_root/` mode `0500`, and for ALL `12` targets: exact SHA-256 of `{pdb}.cif.gz`, `{pdb}-assembly1.cif.gz`, and `{pdb}_ba1_clean.cif` (`0400`), live read-only re-parsed `entry` & `assembly1` revision metadata, BA1 chain bijection, exact native chain order, equivalence classes, and `native_self_check_ok` / `expected_native_pr_interfaces` match vs `eval_v4`.
2. **Mandatory Zero-Drift Reconciliation**:
   - **All `12/12` targets (`480` slots)**: Exact match on `exec_ok`, `geom_feasible`, `raw_rank_score`, `selected_slot`, `raw_unconstrained_top1_slot`, and `J_target`.
   - **All `8` original valid `eval_v4` targets (`T01..T07, T10`, `320` slots)**: Exact bit-for-bit equality on `complete_pr_interfaces`, `dockq_reason`, `pr_dockq_equal`, `pr_fnat_equal`, `pr_prec_equal`, `pr_irmsd_equal`, `pr_lrmsd_equal`, `pr_interfaces`, `native_to_pred_chain_map`, `fold`, `disposition`, `Y_prim`, and `Y_raw`.
   - **Explicit `PP` Diagnostic Key-Order Diff Allowance (Narrow & Isolated)**: Per Codex #1 `§317.3` & Codex #2 `§173`, non-primary `pp_interfaces` keys on `PPR` targets (e.g., `T03`: `B:A -> A:B`) are logged explicitly in `reconciliation_against_eval_v4.pp_diagnostic_key_diffs`. This narrow logging NEVER waives ANY discrepancy in PR metrics, chain maps, fold metrics, selections, `J`, or endpoints.
   - **Halt-on-Drift Rule**: Any anchor, reference, native-self, or reconciliation mismatch raises immediately (`ERR_ADDENDUM_RECONCILIATION_DRIFT`), persists `HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT` in `card6_gate3c_c6_1_global_addendum_v5_ledger.json`, and stops with ZERO retry.
3. **Exclusive Output Paths & Single-Exec Lock**:
   - Lock: `card6_gate3c_c6_1_global_addendum_v5_ledger.json` (must not pre-exist; `O_CREAT | O_EXCL`; records `started_utc`, `first_worker_call_before_utc`, `first_worker_call_after_utc`, `completed_tids`, `finished_utc`, `report_sha256`).
   - Output dir: `live_gate3c_c6_1_addendum_v5_out/` (empty pre-created dir, frozen `0555` on completion; output JSON `card6_gate3c_c6_1_post_hoc_addendum_v5_root.json` frozen `0444`).
   - External ledger: `live_gate3c_c6_1_addendum_v5_external_ledger.json` (frozen `0444`).
4. **Honest Non-Selective Reporting**: Any slot still incomplete/non-finite on `T08, T09, T11, T12` remains strictly governed by original missingness rules (ZERO retry or backfill). The full primary/secondary/`Y_raw`/`J`/7-state/LOCO/CE/TE/admissible-bounds/`R1–R4`/continuous tables and side-by-side `eval_v4 (A)` vs `addendum_v5 (B)` comparison are reported in full regardless of outcome direction.
