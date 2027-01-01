# Phase 7 Card #8 — Stage III (`Gate 0A` Shared Real-Evidence Metadata-Only Registry, Stratification, & Exact Power Census) Execution Annex `v1.0` (`RC7` Final Offline Candidate Closing Codex #1 `§399.2` After Codex #1 `§397` & Codex #2 `§237` Offline `CONVERGED`)

> **STATUS: DRAFT `RC7` (`0o644 0:0`) — PURE WRITTEN SPECIFICATION & OFFLINE SYNTHETIC-FIXTURE CODE REVIEW ONLY**
> **GOVERNING STAGE I PRE-LOCK**: `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` (`55,031 B | 0o444 0:0 | sha256 = 220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c`)
> **GOVERNING STAGE II CLOSURE**: `PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md` (`9,628 B | 0o444 0:0 | sha256 = 9b953ce896e428815c91a4cfb93429565ee39d13605be469bd3910bf647b0f88`; bilaterally `CONVERGED` `OFFICIAL_SEALED_PASS` by `Codex #1 §387` + `Codex #2 §225`).
> **PRIOR AUDIT STANDING**: Codex #1 signed offline `CONVERGED` on `RC5 / v5` (`§397`) and verified all `RC6 / v6` regressions (`§399.3`), requesting one surgical addition to Priority 1.5 control-witness / control-flag consistency checks (`§399.2`). Codex #2 signed offline `CONVERGED` on `RC6 / v6` (`§237`). `RC7 / v7` applies ONLY that surgical addition so **both** auditors converge simultaneously on the identical final offline candidate `RC7 / v7` before any separate frozen `V1.0` / live-authorization submission.
> **STRICT AUTHORIZATION BOUNDARY**: `RC1 / v1` through `RC6 / v6` are preserved 100% untouched. Only `--mode offline_ut` (kernel `seccomp-BPF EPERM`, pure synthetic fixtures, zero live network/real data/GPU) executes in `RC7`; `--mode live_metadata_only` fails closed before creating any lock file (`ERR_LIVE_GATE0A_RC7_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION`).

---

## 1. Exact Surgical Delta Over `RC6 / v6` (`Codex #1 §399.2`)

| Reference | Residual Polish in `RC6 / v6` | Exact Closure in `RC7 / v7` | Offline UT |
|---|---|---|---|
| `#1 §399.2` (7 single-field control-summary contradictions) | `_has_valid_joint_feasibility_credentials` checked enrollment witnesses & `G_ctrl` bounds when `all_ctrl=True`, without cross-checking `exact_ctrl_enumeration_completed`, `controlled_bounds_kind`, `any_scenario_has_unknown_control_status`, `any_scenario_has_verified_illegal_control`, `proven_uncontrollable_witness`, and `unknown_control_witness` at Priority 1.5 | Extended `_has_valid_joint_feasibility_credentials` in `card8_gate0a_registry_v7.py` to enforce full necessary consistency of control flags & attached control witnesses at Priority 1.5 (`STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY`, `power_audit=None`): (1) `exact_ctrl_enumeration_completed=False` forbids `all_ctrl != None` and `controlled_bounds_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"`; (2) `all_ctrl=True` requires `exact_ctrl_enumeration_completed=True`, `p_unc=None`, `u_unc=None`, `any_unk=False`, `any_ill=False` (retaining exact vs outer bound distinction); (3) `all_ctrl=False` requires `G_max>0`, `G_ctrl_min==0`, and `>=1` control witness; (4) any attached `proven_uncontrollable_witness` / `unknown_control_witness` is validated for `1 <= G_enrolled <= G_max`, `G_enrolled ∈ proven_reachable_G_values`, `G_controlled == 0 ∈ [G_ctrl_min, G_ctrl_max]`, exact disjoint `family_partition == projected_active_nodes ⊆ global_q`, `len(rep_ids) == G_enrolled`, `E2 ⊆ E1`, `p_unc.has_unknown == False`, `u_unc.has_unknown == True ∧ any_unk == True`, and `cw.has_illegal == True => any_ill == True` (preserving native multi-scenario coexistence of both `p_unc` and `u_unc` as in `u10`, and keeping infeasible baseline diagnostics isolated as in `u22`) | `u27` |
| `#1 §399.3` (stale comments in `T8`, `T2048`) | Two stale version strings in `run_card8_gate0a_controller_v6.py` docstrings | Normalized all version strings in `run_card8_gate0a_controller_v7.py` cleanly to `RC7 / v7` | `u1..u27` |

---

## 2. Bound Stage III `RC7 / v7` Modules

- `card8_gate0a_power_v7.py` — 3-party verified exact `O(n²)` Bernstein certifier (`183 / 479 / 480 / 481`), bit-length-safe large-fraction serialization, shared cache, pre- and post-item wall-time budgets.
- `card8_gate0a_registry_v7.py` — `4×4` Cartesian registry, exhaustive pairwise `E2` compatibility, full ISO-8601 time/tz validation, provenance-gated single-chain & negative rulings, permutation-invariant same-key merge, Joint Nested (`E2 ⊆ E1`) Scoped-Constraint Solver (`SHARED_GRAPH / E1 / E2 / BOTH_SEPARATE`, rejecting unregistered IDs), baseline-isolated Hopcroft-Karp global derangement + Hungarian closed-subset diagnostic, and full enrollment + control witness/flag self-consistency-gated Priority `1 / 1.5 / 2 / 3 / 4` routing.
- `card8_gate0a_census_v7.py` — Single-pass canonical map normalizer (`canonicalize_entry_keyed_map`) with alias-collision rejection, strict boolean `protein_graph_complete` (default `None` -> unproven `False`), dual-framework-source (`RCSB_SEARCH` & `RCSB_GRAPHQL`) count/key/digest conservation (`pre_exclusion_unique_pdb_entries`), full Rfam cross-reconciliation, conflict-graph completeness gate (`R2` primary), exact `#7B` protein-only `R1 ⊆ R2 ⊆ R3 ⊆ R4`, explicit `TRUNCATED_VIEW_ONLY` worklist warning, hardened 5-source & BA1 parsers, parse-safe Clash transport log, and isolated `mmseqs`/`cmscan` subprocess wrappers.
- `run_card8_gate0a_controller_v7.py` — Pure-stdlib bootstrap, kernel `seccomp-BPF EPERM` in `offline_ut`, pure-stdlib external-manifest content validator before `START_LOCK`, itemized-recomputation full-payload receipt verifier enforcing the 4-way `run_outcome` taxonomy, and `27`-test (`u1..u27`) synthetic suite including embedded `8×8` brute-force `216`-case verification, 6 bad/contradictory enrollment credential checks (`u26`), and all 7 control-witness/flag contradiction checks + 4 native controls (`u27`) (`--mode live_metadata_only` locked closed in `RC7`).

---

## 3. Explicit Routing Priority, Nesting Scope, & 4-Way Outcome Taxonomy (`Pre-Lock v1.0 §5.1–5.3`)

- **Primary Decision Layer**: **`stratified_by_deexposure_rule_R1_to_R4["R2"]`** (`decision_authority = "PRIMARY_DECISION_LAYER"`). Entry-level nesting `A_E2 ⊆ A_E1` holds in every feasible joint scenario (induced family count `G(E2)` need not be `<= G(E1)` when deleting bridge entries splits a component).
- **Exact Routing Priority Order**:
  1. **Priority 1 — Frame Coverage**: `frame_complete == False` -> **`STOP_COVERAGE_INCOMPLETE_FRAME`**.
  2. **Priority 1.5 — Self-Consistent Joint Feasibility & Control Credentials**: missing/unproven `global_feasibility_status`, `joint_nested_feasibility_verified != True`, OR ANY enrollment witness, bounds, control-flag, or control-witness self-consistency contradiction -> **`STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY`** (`power_audit = None`; NEVER `EMPTY`, `PROVEN_FAIL_EXACT_WITNESS`, or `ELIGIBLE`).
  3. **Priority 2 — Empty Cohort**: `G_max == 0` -> **`EMPTY_REAL_ESTIMAND`** iff `auxiliary_retrieval_complete == True`, else **`STOP_COVERAGE_INCOMPLETE_AUXILIARY`**.
  4. **Priority 3 — Low-`G` Stop (`G_min < 6`)**: **`STOP_CONFIRMATORY_PROVEN_G_LT_6`** iff exact enrolled bounds AND complete aux & conflict graph; else **`STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6`**.
  5. **Priority 4 — Confirmatory Gate (`G_min >= 6`)**: **`ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION`** (still `confirmatory_real_data_promoted = False, downstream_status = "UNEXECUTED"`) iff all coverage/graph/feasibility/exact-bounds/power/control/conditional-independence gates pass.
- **Ledger 4-Way `run_outcome` Taxonomy** (always binding `primary_r2_e1_routing`, `primary_r2_e1_stop_category`, `primary_r2_e2_routing`, `primary_r2_e2_stop_category`, and `missing_per_entry_completeness_ids` verbatim):
  1. `FAILED_RETRIEVAL_OR_LOCAL_STEP` -> `COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE`
  2. `COMPLETED_ELIGIBLE_PRELOCK` -> `COMPLETED_ONCE_VERIFIED`
  3. `COMPLETED_PROVEN_SCIENTIFIC_STOP` -> `COMPLETED_ONCE_VERIFIED`
  4. `COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD` -> `COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN`

---

## 4. Future Frozen `V1.0` Live-Run Prerequisites (Strictly Separate Future Application)

No live network request, real database read, or lock consumption is authorized by `RC7`. Only after bilateral offline `CONVERGED` on `RC7 / v7` will a dedicated live-enabled frozen release (`V1.0`) be packaged with frozen `0o444 0:0` annex, 4 modules, `historical_80_manifest`, `local_assets_manifest`, and non-self-referencing `live_manifest` for explicit dual-Codex live authorization.
