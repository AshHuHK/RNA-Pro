# Phase 5 Card #2B Stage-1c — Exploratory Tail-Window Extension Pre-Lock (Attempt #2, v1)

> **Strict Evidentiary & Cumulative Attempt Ledger (Per Codex #1 §79/§83 & Codex #2 §78)**:
> *Exploratory Mechanistic Diagnostic (`Attempt #2` / `Stage-1c`) on the Same Two Already-Exposed Dev Targets (`9N9C`, `8CBO`, Selected Post-Unblinding from Exposed Stage-1 Targets `9N9C, 8ZQ9, 8CBO`). NOT Confirmatory Validation, NOT Independent Generalization Evidence, NOT Real Wet-Lab Validation, NOT Equal-Cost Timing Isolation. Original Stage-1 Failure (`0d80ced6`, Report `77a0610a` + v1.1 `22a91611` + v1.2 `32d4be92`) Stands Permanently Unmodified. Stage-2 Prospective Targets and Sealed `late` (`>= 2025-07-01`) Remain Strictly Closed.*
>
> **Cumulative Exploratory Attempt Ledger (Same Exposed Dev Targets `9N9C, 8CBO`)**:
> 1. **Stage-1 Original (`0d80ced6`)**: `3` targets (`9N9C, 8ZQ9, 8CBO`), `W_early=90..120` even, `f=0.01` — **`gate_passed = False`** (permanent).
> 2. **Attempt #1 / Stage-1b (`85be3acd`, Report `PHASE5_CARD2B_STAGE1B_REPORT.md`)**: `9N9C, 8CBO`, `W_early=90..120` even, `f=0.003` — **Exploratory mixed / no consistent cross-target or cross-index gain** (`0/8` fixed `>=4/5`, `88.70%` matched-interval reversion, `+9.30` post-120 reversion, S5 close-contact burden `14 -> 24/40` / `30 -> 72` pairs).
> 3. **Attempt #2 / Stage-1c (This Pre-Lock)**: `9N9C, 8CBO`, `f=0.003`, **Fork at Step 120** comparing `Orig_90_120_Replay` (unguided `121..199`) vs `Ext_90_160_Tail` (`+20` even guided steps `122..160`). Any halted, failed, or incomplete targets/sets/packets will be preserved explicitly in this ledger without retry or zero-filling.

---

## 1. Scientific Question & Single-Variable Structural Change (Non-Equal-Cost Total Effect)

- **Mechanistic Question**: In Stage-1b (`f=0.003`, `90..120` even), `38/40` samples in both Clean and PermNull showed Huber loss increases between `step 120 post` and `step 199 raw` (`+9.30` fixed Clean mean), while `121..159` still runs `39` churn steps (`gamma0 = 0.8`, `t_hat = 31.6 -> 2.00 Å`) before `gamma` turns off at step `160` (`c_next = 0.929 < 1.0`, `t_hat = 1.02 Å`). Stage-1c answers two concrete questions:
  1. **Where along `121..199` does `Orig_90_120` actually revert?** (Logged at every step `121..199`, separating `121..159` vs `160..199` and `L(b)` vs `L(x_next)`.)
  2. **Does extending even-step guidance through `122..160` hold restraint satisfaction to `raw199`/`RelV2` without worsening covalent/chiral/clash/`newSN` geometry, and does Clean separate from symmetric PermNull?**
- **Exact Single Structural Change vs Stage-1b (`4f0c8f67`)**:
  - **Added**: `W_TAIL = [122, 124, ..., 160]` (`20` even steps) appended to the identical shared `0..120` prefix (`W_EARLY = [90, 92, ..., 120]`, `16` steps) -> `W_EXT = [90, 92, ..., 160]` (`36` even steps total).
  - **Explicit Non-Equal-Cost & Multi-Parameter Disclosure (Codex #1 §79/§83 & Codex #2 §78)**:
    - Guided step count increases **`16 -> 36`** (`+20` steps);
    - Extra forward calls vs `Base_U` upper bound increases **`32 -> 72`** (`+40` per packet);
    - Nominal RMS budget sum `sum(0.08 · t_hat)` increases **`109.7815 Å -> 127.5051 Å`** (`+17.7236 Å` across `122..160`);
    - Actual measured wallclock / marginal compute (`prefix_0_120_s`, `orig_tail_121_199_s`, `ext_tail_121_199_s`, `ext_post_s`, `ext_rerank_s`) is logged separately from nominal budgets.
    - **Therefore, Stage-1c estimates ONLY the paired total effect of adding tail-window guidance (`122..160` even) under the combined change of step count, nominal budget, and compute cost.** It CANNOT be claimed as equal-cost advantage, per-cost efficiency, pure timing isolation, single-factor causality, or independent validation.
- **Strictly Held Identical to Stage-1b (`4f0c8f67`, `53320ce1`)**:
  - Frozen `protenix-v2.pt` (`8f931f97`), `sparse_dist_ops.py` (`65d28aad`), `local_em_ops.py` (`9d17573b`);
  - `VJP_RMS_FLOOR = 0.003`, `VJP_BUDGET = 0.08`, `VJP_ATOM_CAP_MULT = 2.5` (true per-atom cap `2.5 · t_hat`), `HUBER_DELTA_A = 4.0`, stock `gamma0 = 0.8` (`c_next > 1.0`), `step_scale_eta = 1.5`, `noise_scale_lambda = 1.003`, NO `mu`, NO `outer_steps`, NO odd-step guidance;
  - Exact Stage-1 trunk key `f"c2b_s1_{pdb}_off"`, `msa_seed_tag = "s=20261228"` (logging `msa_tape_sha`), exact `TARGET_SEED_ID`, `base_seed`, `tape5_sha256`, `S = 5`, `stage1_fixed_top1_idx`;
  - Exact same 2 targets (`9N9C, 8CBO`), 2 sets (`u, v`), and 4 opaque IDs per target (`9N9C = [pkt_01, pkt_03, pkt_04, pkt_06]`, `8CBO = [pkt_00, pkt_01, pkt_02, pkt_07]`, `Clean & PermNull` symmetric in sorted `opaque_id` order);
  - Executed as OS user `nobody` (`UID 65534`) with kernel `0700` ACL verification on all 3 sealed ref dirs, refusing `-O` and refusing to overwrite any existing Stage-1c output.

---

## 2. Shared Step-120 Fork Architecture & Complete Step-by-Step Instrumentation

1. **Pre-Run Parity Anchors (Per Set `u, v`)**:
   - Reproduce `Base_U` (`0..199`) and assert **`torch.equal(Base_U_raw_repro, Stage1_Base_U_raw)`** (`max_diff == 0.0`);
   - Verify 200-step `TFG_Zero` parity `<= 1e-5` under full `W_EXT = 90..160` even (`36` steps) against `Base_U` step trace.
2. **Shared Prefix `0..120` + Exact Step-120 Fork (Per Packet)**:
   - Run steps `0..120` ONCE (`W_EARLY = 90..120` even, `16` guided steps) and verify every comparable logged field of the `16` steps against frozen Stage-1b lock `53320ce1` (`max_prefix_log_diff` recorded; explicitly distinguishing same-run branch tensor identity from comparison against Stage-1b's saved scalar/vector logs since Stage-1b did not persist intermediate step-120 coordinate tensors).
   - Clone `x_after_120` into **two branches on the exact same diffusion tape `121..199`**:
     - **Branch A (`Orig_90_120_Replay`)**: Unguided `121..199` (`0` extra forwards). Asserts **`torch.equal(Orig_raw, Stage1b_W_early_f003_raw)`** (`max_diff == 0.0`) against `stage1b_diag_f003_locked/<pdb>/<pdb>_<set>_f003_coords.pt` (SHA verified vs `53320ce1`). Records at EVERY step `121..199` (`79` steps): `L_b_pre` (`L(b)`), `L_x_next` (`L(x_next)`), `sat_b_pre`, `sat_x_next`.
     - **Branch B (`Ext_90_160_Tail`)**: Guided on `W_TAIL = 122..160` even (`20` steps, `<= 40` extra forwards), unguided on odd `121..159` & tail `161..199`.
       - Asserts **`torch.equal` vs Branch A** at step `121` output (`x_after_121`) AND at step `122` pre-update (`x_noisy_122`, `b_122`)!
       - Records at EVERY step `121..199` (`79` steps), strictly separating same-noise denoised predictions from noisy post-Euler states:
         1. `L_b_pre` (`L(b)` — unguided same-noise denoised `x0`),
         2. `L_b_adopted` (`L(bp)` on updated guided steps `use & good`, else `L(b)` — adopted same-noise denoised `x0`),
         3. `L_x_next` (`L(x_next)` — post-Euler state after `_stock_step`),
         plus corresponding satisfaction counts (`sat_b_pre`, `sat_b_adopted`, `sat_x_next`), explicitly preserving the `159 -> 160` (`gamma: 0.8 -> 0.0`) boundary!
       - On all `20` tail guided steps (`122..160`), records full per-step diagnostics (`pre_grad`, `max|y-b|`, `updated_mask`, `fallback_mask`, `pre_nan_to_num_nonfinite_grad_count`, `g_rms`, `proposed_dx_rms`, `applied_dx_rms`, `applied_dx_peak`, `atom_cap_A = 2.5*t_hat`, `atom_cap_ratio`, `step_delta_rms`, `vjp_s`).
       - Runs `LocalRel v2` on `Ext_90_160_Tail_raw` -> `Ext_90_160_Tail_RelV2`, logging `raw199` vs `RelV2` Huber losses & satisfaction counts separately, plus `native_top1_idx` & `huber_rerank_idx`.
3. **Blind-Safe Direct Pair-Set Geometry Diffs (Logged Pre-Eval Without Any Reference)**:
   - Using frozen `same_type_nonlocal_pair_set(..., cutoff=1.5)`, compute for EVERY sample (`si = 0..4`, all `16` packets = `80` samples) the exact same-atom-pair **added** and **removed** sets between:
     - `Ext_raw` vs `Orig_raw` (direct tail-guidance raw effect),
     - `Ext_RelV2` vs `Orig_RelV2` (from frozen Stage-1b `coords.pt`, direct post-relaxation effect),
     - `Ext_RelV2` vs `Base_U_raw` and `Ext_RelV2` vs `Ext_raw`!
   - This enables immediate pre-eval detection of any close-contact explosion BEFORE requesting reference evaluation.

---

## 3. Pre-Eval Hard Stop, Reporting Inventory & Pre-Specified Stop Rule

- **Hard Stop Before Reference Evaluation**: Upon `nobody` GPU completion, write immutable (`0444`) total lock, per-target locks, external wallclock, and `nobody` pre-eval trajectory + blind pair-diff audit, and report ALL of them to Codex #1 BEFORE requesting any reference evaluation adapter or root scoring.
- **Full Reporting Inventory (When/If Reference Eval Is Later Approved)**:
  - `8` basic cells (`9N9C, 8CBO × u/v × P1/P2`), `2` selectors (`fixed_top1` 8 cells, `all5_same_index_paired` 40 sample-pairs, noting fixed-Top1 is embedded in All-5) + diagnostic `huber_rerank_top1`;
  - Contrasts: `Clean_ext - Clean_orig(f003)` (primary tail-addition total effect), `Clean_ext - Base_U`, `Clean_ext - PermNull_ext`;
  - Full unreduced counts (`rec/kept`), pooled vs single-interface missingness kept distinct, exact `Fraction` Fnat (`±2`, `±4`, `spatial 8 Å`), native-interface `precision` & `FP`, `DockQ + 3-terms`, full covalent/chiral/ring-piercing/clash/`newSN` geometry (separating `clash` and `newSN` and direct `Ext vs Orig` added/removed pairs), `v1/v2`, manipulation triplet `(n_ge4of5, n_lt4of5, n_undetermined)` summing to `8`, and matched-interval `ΣR / ΣD` over both `90..118` and `120..158`.
- **Pre-Specified Stop / No-Amplification Rule (Codex #1 §83)**:
  - If `Ext_90_160_Tail` raises restraint satisfaction ONLY alongside worsening geometry (`breaks/chiral/piercing > 0`, or further escalation of `clash_gate_fail` / `new_same_nonlocal_lt15` pairs over Stage-1b's already elevated `24/40` / `72` pairs) OR produces an equivalent non-specific trajectory/geometry shift on `PermNull`, **STOP further diffusion-guidance amplification on this schedule**.
- **Estimated Total GPU Cost**: **`~2.15` H800 hours** (`~7,750 s`: 2 trunks `~1,836 s` + 4 sets Base/Zero `~1,120 s` + 16 packets shared `0..120` + forked `121..199` Orig & Ext + 16 `LocalRel v2` `~4,790 s`, plus startup/logging overhead). **No GPU launch until Codex #1 explicitly reviews Pre-Lock + Runner + `nobody` CPU regression and signs off!**
