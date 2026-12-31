# Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Evaluator-Bugfix Addendum Protocol (`v2`)

> **Supersedes `v1` (`0c9081ab...`, preserved `0444` untouched)** to align 100% with Codex #1 `§321.3` & `§321.4` and Codex #2 `§175`: specifies exact strict Python-type & IEEE-754 64-bit equality semantics, exact narrow `PP` undirected-pair & unequal-length reversal rule with zero-truncation full logging, lock-first pre-reference execution order, pre-scoring native self-check, kernel `seccomp-BPF` full-process-tree network isolation, bound canonical paths, and external launcher failure/success ledger.

- **Classification**: **Strictly Post-Hoc Technical Addendum** (`POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING`), proposed AFTER observing partial results & missingness patterns of the sole original pre-locked primary receipt `eval_v4` (`14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58`, `D = 2/3`).
- **Immutability Guarantee**: Frozen `eval_v4` (`14fc0ce3...`), `eval_v4` lock (`a8c76c1c...`), `eval_v4` report (`91ad187c...`), `eval_v4` Erratum `v2` (`8c1ab2f6...`), `eval_v3` halted chain (`c2e245bd...`, `92d2e243...`, `2c14d0b3...`), `dockq_worker_v2` (`5bd6799e...`), `eval_v5_addendum` (`2d8d6773...`), `live_gate3b_c6_1_blind_v4_out/` (`4d5c6c79...`), and `live_gate3c_c6_1_refs_v4_root/` (`0500 0:0`) are NEVER modified, overwritten, or merged with this addendum.

---

## 1. Known Prior `eval_v4` Results & Single Pre-Locked 480-Slot Execution Path

1. **Original Primary Receipt (`Option A`, permanently preserved)**: Track-1 `N = 0`; Track-2 finite cohort `N = G = 12, CE = TE = 1/12`. Primary `M1_LREL vs M0_LREL` (`Y_prim`): `D = 2/3`, 9-cell `{00:6, 11:2 (T03, T10), ??:4 (T08, T09, T11, T12)}`, `A = 0, A/D = 0`, missing-data admissible range `[-1/3, +1/3]` (NOT a CI). Secondary `LREL vs RAW` (`Y_prim`): `00:6, 01:2, 0?:3, ??:1`, `D = 2/3, A = +1/6, A/D = +1/4`, range `[+1/12, +1/2]` (delivery-coupled secondary endpoint only; `T03/T10` already had `Y_raw = 1`).
2. **Single Pre-Locked Path (ZERO Dual-Path Trialing)**: Full `12` targets × `4` arms × `2` sets × `5` slots = **`480` slots** evaluated ONCE under approved `dockq_card6_full_iface_worker_v3.py` (`13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2`) via `eval_phase5_card6_c6_1_addendum_v6.py` (`d4f2427a3b20247648b048a9b2f20b9ca17cbad6c88db72606d620129bbcc0c8`). Makes NO promise that all 4 previously incomplete targets (`T08, T09, T11, T12`) will yield valid PR-DockQ; any still-incomplete slot remains governed by original missingness rules.

---

## 2. Exact Equality Semantics, 480-Slot 1-to-1 Verification & Narrow `PP` Diagnostic Rule

1. **Strict Type & IEEE-754 Bit-Exact Equality (`strict_type_and_bit_equal`)**:
   - Defined recursively as exact Python `type(a) is type(b)` (rejecting `True == 1` and `int == float`) AND for finite `float` values exact IEEE-754 big-endian 64-bit byte equality (`struct.pack("!d", a) == struct.pack("!d", b)`, rejecting `+0.0 == -0.0` and any `>= 1` ULP drift).
2. **Strict 1-to-1 480-Slot Structure & Tag Verification**:
   - Per target: asserts exact `40` unique exported tags AND exact `40` returned worker tags equal to the planned `4 × 2 × 5 = 40` tag set (NEVER silently coerces missing tags to `SLOT_EXEC_FAILED`).
   - Across all `12` targets × `4` arms × `2` sets: asserts exact `len(samples) == 5`, `samples[i].slot_idx == i` (`i = 0..4`), and exact `strict_type_and_bit_equal` match on `exec_ok`, `geom_feasible`, `raw_rank_score`, `expected_perm_budget_prod_cq_fact`, `n_valid_intraclass_bijections_evaluated`, `selected_slot`, `raw_unconstrained_top1_slot`, `J`, and `J_target`.
   - Across all `8` originally valid `eval_v4` targets (`T01..T07, T10`, `320` slots): asserts exact `strict_type_and_bit_equal` match on `complete_pr_interfaces`, `dockq_reason`, `pr_dockq_equal`, `pr_fnat_equal`, `pr_prec_equal`, `pr_irmsd_equal`, `pr_lrmsd_equal`, `pr_interfaces`, `native_to_pred_chain_map`, `fold`, `Y_set`, `Y_raw_set`, `disposition`, `Y_prim`, and `Y_raw` — **ZERO waiver on any PR, mapping, fold, selection, `J`, or endpoint field**.
3. **Pre-Specified Narrow `PP` Diagnostic Rule & Zero-Truncation Full Log (`§321.3 #1` & Codex #2 `§175`)**:
   - Applies **EXCLUSIVELY** to the non-primary diagnostic dictionary `pp_interfaces` on the 8 originally valid targets (PP interfaces NEVER enter PR ranking, selection, `J`, `Y_prim`, `Y_raw`, or `R1–R4`):
     - Key format must match `^[A-Za-z0-9]:[A-Za-z0-9]$` with distinct known native chains and zero duplicate undirected pairs;
     - The **set of undirected chain pairs** must be **100% identical** between `eval_v4` and `addendum_v6` (zero added pairs, zero deleted pairs, zero renamed pairs);
     - Every key in `addendum_v6` must respect exact native `n_chains` order (`pos[c1] < pos[c2]`);
     - **Same direction (`old_key == new_key`, e.g., `T01 A:B`)**: requires `strict_type_and_bit_equal` (`0` ULP drift on `DockQ` and `fnat`);
     - **Expected reversed direction (`old_key == "b:a"`, `new_key == "a:b"` ONLY where `pos[a] < pos[b]` AND `nat_equiv_class[b] < nat_equiv_class[a]`, e.g., `T03` `A=77 aa, B=1211 aa`)**:
       - Requires `strict_type_and_bit_equal` on `fnat` (`0` ULP drift);
       - If `len(a) == len(b)`: requires `strict_type_and_bit_equal` on `DockQ` (`0` ULP drift; any receptor-switch shift halts!);
       - If `len(a) != len(b)`: allows ONLY `|new_DockQ - old_DockQ| <= 1e-6` to accommodate `~1e-9`-level DockQ 2.1.3 Kabsch superposition-order rounding independently demonstrated in Codex #1 `§321.3` (`0.9886662537 -> 0.9886662529`). Any `|ΔDockQ| > 1e-6` halts with `ERR_ADDENDUM_RECONCILIATION_DRIFT`;
     - **Full un-truncated disclosure**: EVERY reversed slot is recorded in `reconciliation_against_eval_v4.pp_diagnostic_key_diffs` (ZERO truncation, including `slot`, `undirected_pair`, `chain_lengths`, `eval_v4_key`, `addendum_v6_key`, both `DockQ`/`fnat`, exact deltas, and `verdict`). Any new `pp_interfaces` appearing on previously missing `T08, T09, T11, T12` are reported solely as newly available information and never counted in the 320-slot PP diff list.

---

## 3. Execution Order, Kernel Network Isolation, Single-Exec Lock & Launcher Contract

1. **Kernel-Level Inherited Network Isolation (`seccomp-BPF`, `§321.4 #4`)**:
   - Both `launch_card6_addendum_v6.py` and `eval_phase5_card6_c6_1_addendum_v6.py` install an irreversible x86_64 Linux `PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` blocking `socket(AF_INET | AF_INET6 | AF_PACKET)` with `EPERM`, inherited across EVERY child interpreter (`alphalink2_t22` `dockq_worker_v3` AND `protenix` `nobody` export/reducer via `os.setgroups([]) / setgid(65534) / setuid(65534)`), WITHOUT unsetting or modifying inherited proxy environment variables (`AGENTS.md` compliant).
2. **Exact Chronological Stage Order (`§321.4 #1–#3`)**:
   - **Pre-Lock (Zero `refs_v4_dir` Contact)**: Check `uid == 0`, `CUDA_VISIBLE_DEVICES == ""`, install `seccomp-BPF`, reject symlinks, bind exact resolved paths (`PINNED_BLIND_DIR`, `PINNED_BLIND_AUDIT_JSON`, `PINNED_REFS_V4_DIR`, `PINNED_OUT_DIR`), verify all `17` non-reference pinned anchors + `protocol_v2` SHA, verify `eval_v4` lock `COMPLETED_ONCE`, and verify blind lock & audit anchors.
   - **Exclusive Global Lock (`O_CREAT | O_EXCL`)**: Acquire `card6_gate3c_c6_1_global_addendum_v6_ledger.json` **BEFORE opening any file in `refs_v4_dir` or creating `tmp_work`**. Any pre-existing lock (`IN_PROGRESS`, `HALTED_*`, or `COMPLETED_ONCE`) halts immediately with zero reference access and zero retry.
   - **Step A (Lock-Protected Read-Only Reference Audit)**: Verify `refs_v4_dir` (`0500 0:0`), all `12 × 3 = 36` files (`0400 0:0`) exact SHAs, live read-only re-parsed `entry` & `assembly1` revisions, BA1 bijection, native chain order, and equivalence classes.
   - **Step B (Pre-Scoring Native-Only Self-Check)**: Invoke `dockq_worker_v3` with `pred_cifs = []` across ALL `12` targets BEFORE any prediction scoring; verify exact match of `native_self_check_ok` and `expected_native_pr_interfaces` vs `eval_v4`.
   - **Step C (480-Slot Scoring)**: Export 40 prediction CIFs per target (`nobody`, `setgroups([])`, `seccomp` inherited), verify exact 40 unique tags, score via `dockq_worker_v3`, record `first_worker_call_before_utc`, `first_worker_call_after_utc`, and per-target `completed_tids`.
   - **Step D–F (Reduction, Reconciliation & Freezing)**: Run genuine `nobody` reducer (`0a5247a7` + `0aa04420`), execute full 480-slot `reconcile_addendum_against_eval_v4`, record `finished_utc` and `total_addendum_wall_s` AFTER reconciliation completes, write & freeze `live_gate3c_c6_1_addendum_v6_out/card6_gate3c_c6_1_post_hoc_addendum_v6_root.json` (`0444 0:0`), freeze `out_dir` (`0555 0:0`), update & freeze lock (`0444 0:0`). Any exception or manual interruption leaves lock (`HALTED_*` or `IN_PROGRESS`) permanently blocking re-runs.
3. **External Launcher (`launch_card6_addendum_v6.py`)**:
   - Verifies exact SHAs of `eval_v6`, `worker_v3`, and Protocol `v2`, creates empty `live_gate3c_c6_1_addendum_v6_out/` (fails if pre-existing), executes `eval_v6` strictly ONCE, and writes & freezes `live_gate3c_c6_1_addendum_v6_external_ledger.json` (`0444 0:0`) on **BOTH success AND failure** (including pre-lock preflight errors).
4. **Full Parallel Side-by-Side Reporting**: Reports `eval_v4 (A)` and `addendum_v6 (B)` side-by-side with full 12-target `CE`/`TE` tables, 9-cell counts, missing-data bounds, LOCO, `J`, 7-state dispositions, `R1–R4`, and continuous denominators, explicitly noting that any difference in conditional means across different valid subsets reflects sample-composition change rather than model performance change.
