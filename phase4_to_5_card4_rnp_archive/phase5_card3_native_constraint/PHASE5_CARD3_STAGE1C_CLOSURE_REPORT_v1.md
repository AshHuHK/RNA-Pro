# Phase 5 Card #3 Stage-1C Closure Report v1 (`9N9C set u`, Controlled Single-Shot Reference Diagnostic)

> **Formal Verdict & Operational Decision**
> - **Pre-Locked Decision Tree Outcome (`v2` `c9a3d3bd` + Addendum `v2.1` `209412f0`)**: **`D4_DIRECTIONAL_NEGATIVE_OR_NULL`** (strictly scoped to single previously exposed target `9N9C set u`).
> - **Operational Decision**: **`STOP`** on the current `9N9C set u`, `Boltz-2 2.2.1` `force=False` native `ContactConditioning` (`K=5`, `max_distance=18 Å`) recipe — **NO multi-target GPU expansion** and **NO relaxation substitution** for missing positive interface evidence.
> - **Preserved Prior Verdicts (Unchanged)**: Stage-1 **`STOP_AT_BLIND_DIAGNOSTIC`** (`3339f7db...`, closure chain `PHASE5_CARD3_STAGE1_CLOSURE_REPORT_v1.md` + Errata `v1.1`/`v1.2`) and Stage-1B **`CONVERGED_PATTERN_C_MIXED`** (`a294b623...`, `PHASE5_CARD3_STAGE1B_CLOSURE_REPORT_v1.md` `a77159bd...`) remain permanently unchanged.
> - **Mandatory Evidentiary Scope**: Single previously exposed dev target only (`target_pdb = 9N9C`, `n_exposed_targets = 1`, `max_independent_units = 1`, **`n_unexposed_independent_targets = 0`**); `boltz2_training_cutoff = UNKNOWN`, `boltz2_template_cutoff = UNKNOWN`, `boltz2_training_inclusion = UNVERIFIED`; `80` deduplicated tensor-group slots map to `90` protocol slots (`B` and `U` each reuse 5 shared noise indices 4× without increasing sample size); Layer-2 reuses the **exact same 80/90 scored observations** as Layer-1 (exploratory stratification, **NOT** independent validation); all leave-one-out (`LONO`/`LOPO`/`LOCO`) ranges are **influence diagnostics, NOT confidence intervals**; zero generalization, equivalence, or biological causal claims.

---

## 1. Frozen Artifact Ledger & Independent Audit Attribution

### 1.1 Provenance & SHA-256 Table (`RFM_rnp_exec/phase5_card3_native_constraint/`)

| Role | Relative Path | Mode / Owner | Bytes | SHA-256 |
|---|---|---|---:|---|
| Pre-Lock Protocol v2 | `PHASE5_CARD3_STAGE1C_REF_DIAGNOSTIC_PRELOCK_v2.md` | `0444 root:root` | 42,512 | `c9a3d3bd1705f4524cbeb0b157bbf53ea7ed0a11c4b8d2d58fdca55393a35c11` |
| Stat Addendum v2.1 (supersedes on ambiguity) | `PHASE5_CARD3_STAGE1C_PRELOCK_v2_STAT_ADDENDUM_v2.1.md` | `0444 root:root` | 6,453 | `209412f0033a7f370468a8da8d34aa271a259c7da14f05fbdd8fbb69466951e7` |
| Step-1 Projector v3 | `project_9n9c_layer2_manifest_v3.py` | `0444 root:root` | 43,590 | `87c1000038fae1f9645739951c1da2616fcc22ff15054d30c1c9de5f575aad12` |
| Single-Target Ref Stager v1 | `stage_9n9c_ref_only_v1.py` | `0444 root:root` | 35,569 | `d354cc8c95c08401790dbc5d7322bd8c695953ffe9833d62e72fb8e7078110fa` |
| Stage-1C Evaluator v4 | `eval_phase5_card3_stage1c_ref_diag_v4.py` | `0444 root:root` | 328,063 | `ccbb38c8c9da78fc8742237b976bb7edab45564f052fb12062948fb48c868c48` |
| Step-1 Projection JSON (9N9C-only) | `stage1c_9N9C_layer2_projection_v1/9n9c_layer2_projection.json` | `0444 root:root` | 2,259 | `9491e6b5a11ddf7ca33ee1e151bea2b50a978620567f478915b5ab9d42ea02db` |
| Step-1 Projection Manifest | `stage1c_9N9C_layer2_projection_v1/PUBLISH_MANIFEST.json` | `0444 root:root` | 333 | `5eae9088d62526c30f2f0e161b140a996f56f8ebad639bac34b188c95c2ea688` |
| **Published Bundle Manifest** | `stage1c_9N9C_u_eval_parent_v1/stage1c_9N9C_u_ref_diag_v1/PUBLISH_MANIFEST.json` | `0444 65534:65534` | 586 | `1d7e13fd64a899ebdd3914884e523a9b13cbfbc1aa0ba21ce34c7f7669dcd639` |
| **Published Layer-1 Report** | `stage1c_9N9C_u_eval_parent_v1/stage1c_9N9C_u_ref_diag_v1/stage1c_layer1_opaque_report.json` | `0444 65534:65534` | 10,386,796 | `abf75bf2500fa1beae649145dc65b7ae62d98e1ebf3da957c2916b562f0c13c2` |
| **Published Layer-2 Report** | `stage1c_9N9C_u_eval_parent_v1/stage1c_9N9C_u_ref_diag_v1/stage1c_layer2_stratified_report.json` | `0444 65534:65534` | 3,512,493 | `64f1a73a09386c997ceb131c5e5d175b0acc180f103ac6730f011c08970cd5ba` |
| External Log: Step 1 run / wallclock | `stage1c_projection_v1_external_{run,wallclock}.log` | `0444 root:root` | 129 / 240 | `d4c7c35f2f9dfcb26723244f27e6b8f8dcefc8db918253c75e14245babd80582` / `588a61642bc7bc293558d5fafebdef18dd1e5be731380102f7184a96c21e0587` |
| External Log: Substep 2.0 run / wallclock | `stage1c_preval_v4_external_{run,wallclock}.log` | `0444 root:root` | 85 / 225 | `22af903134c1d43c50199d4f2e0a73dc9049e5247e874be2df32f27787be6ecd` / `9fbfcf6a4f3166f7019c269b79482d634aa4c3759c090a0c3cda1dfd3b116897` |
| External Log: Substep 2.1 run / wallclock | `stage1c_ref_stage_v1_external_{run,wallclock}.log` | `0444 root:root` | 146 / 219 | `42a8405bc3854de53fbd18f5cc77041f8c4f8c623a5f5dd8287207e2242c3c2e` / `52081be04287e3a94847299b51b5918bde3ac3d51cc9213ceacf1f8951124ed0` |
| External Log: Substep 2.2 run / wallclock | `stage1c_9N9C_u_v4_external_{run,wallclock}.log` | `0444 root:root` | 164 / 228 | `f3ad151b1db1689a1a7a42892da6947fd50617d663e615a42213988166931348` / `813c7bf3764e472a2bc4c6e94909dce800634b34ae30d41246dc4814f0525730` |
| External Log: Substep 2.3 lock `0700` | `stage1c_ref_lock0700_v1_external_run.log` | `0444 root:root` | 42 | `30f7670c744ed15fbb404ad6bda8415f8dea37dde6cabb4e15449d2c086911ba` |
| External Log: Standalone `nobody` verify | `stage1c_9N9C_u_v4_verify_bundle.log` | `0444 root:root` | 335 | `19e2c6a546a082ff06edd1fb7945abc7667f8619101c128d58e11ad35201270d` |

### 1.2 Explicit Attribution Boundary (Executor Record vs Independent Audits vs Published Report)

1. **Executor-Recorded Execution & Directory State (AGY)**:
   - Sequential single-shot CPU-only run (`zero GPU`, `zero re-inference`, `zero touch` on `8ZQ9`/`8CBO`/other sealed targets/`late`): Step 1 (`root`, `87c10000`, `214 ms`, `exit=0`) -> Substep 2.0 (`nobody`, `ccbb38c8 --prevalidate_only`, `5,075 ms`, `exit=0`, `cif_opens=0 proj_opens=0 out_dir_created=FALSE`) -> Substep 2.1 (`root`, `d354cc8c --stage_9n9c_real`, `201 ms`, `exit=0`, single read of `9N9C-assembly1.cif.gz` into `0750 root:65534`) -> Substep 2.2 (`nobody`, `CUDA_VISIBLE_DEVICES=''`, network-blocked, private `TMPDIR`, `ccbb38c8 --run_9n9c_stage1c`, `396,321 ms` external / `~389.66 s` internal, `exit=0`) -> Substep 2.3 (`root`, `d354cc8c --lock_staged_dir_0700`, executor-recorded `<1 s` & `exit=0`, narrowed `stage1c_9N9C_ref_only_v1/` back to `0700 root:root`) -> Standalone `nobody --verify_bundle` (executor-recorded `<5 s` & `exit=0`).
   - Executor-recorded untouched/locked states: `day0_gate_20261227/track_0a_msa/refs_asm1` remained `0700 root:root` throughout; `stage1c_9N9C_ref_only_v1/` holds two `0444 root:root` files (`9N9C-assembly1.cif.gz` `189,882 B` SHA `d9f51416322c511b030a5fe3e985a3dcf55f78d78a85338f6390af0195738e0f`, `PUBLISH_MANIFEST.json` `831 B` SHA `c7512688a4d989285b7e3307171d1bf0cf195330d299f616b081f9cf4d39b47a`) inaccessible to `nobody` after Substep 2.3; Step 1 was never re-run and `4cd5ed2c` was never re-opened. Note: external log files corroborate the sequential run but cannot by themselves prove the absence of any unlogged access outside those processes.
2. **Independent Engineering & Slot Recomputation Audit (Codex #1 §158)**:
   - Independently verified all 10 external logs (`0444 root:root`, recorded SHAs & `214 / 5075 / 201 / 396321 ms` `exit=0`, `LOCKED_0700`, `roundtrip_ok`); verified `C3_DIR 0755 root:root`, output parent `0700 65534:65534`, child `0755 65534:65534` with exactly 3 `0444` files (`1d7e13fd / abf75bf2 / 64f1a73a`), projection dir `0755 root:root` (`9491e6b5 / 5eae9088`), and `stage1c_9N9C_ref_only_v1` narrowed to `0700 root:root` (unreadable/untraversable by `nobody`; directory boundary checked without entering or reading staged files or `refs_asm1`).
   - Independently re-ran frozen `ccbb38c8 --verify_bundle` as `UID/GID 65534`, CPU-only, network-blocked on the published 3-file bundle + projection: `work_codex1/p5_c3_verify158.json` matched `stage1c_9N9C_u_v4_verify_bundle.log` (`19e2c6a5`) **byte-for-byte** (`tol=1e-13`, `all_0444=true`, `roundtrip_ok=true`, `D4`).
   - Independently recomputed slot-level metrics & exact rational masks (`work_codex1/p5_c3_stats158.py` `b4d090e9`, `.txt` `ebb47f20`) without calling evaluator summary functions: verified 16 tensor groups, 80 unique slots, 90 formal slots, `5/5` `pkt_01(C)`–`pkt_06(W)` cancellation, primary `M0/M1 = 44/36` (`0` ties, `S_MAP_1` differs on `10/80`), 7 metrics × 3 strata × 3 contrasts, 4 within-draw contrasts, and 8 exact `Clean` masked `Fnat` means.
3. **Independent Statistical & Disclosure Recomputation Audit (Codex #2 §95, `CONVERGED`)**:
   - Independently audited `abf75bf2` / `64f1a73a` / `1d7e13fd` under combined `v2 + v2.1` rules (`work_codex2/phase5_statistical_review95.md`, SHA `6c3d2b72e19fea8a66efeb6da7226beaf0c8f596f0e5f4011defe6949cdc9c59`) without opening reference structures, sealed manifests, code, or tensors.
   - Independently reconstructed from raw slot tables **all `1,192` summary objects**, **all `5,960` `LONO`, `3,352` `LOPO`, and `16,760` `LOCO` values**, **all `1,190` defined weighted leverage ratios** (plus the `2` near-zero entries at `~1.518e-18`, correctly treated as zero under `1e-12` tolerance -> `leverage = null (zero_net_mean)`), **`104` packet/group fractions**, and **`40` complete/observed macro fractions** — 100% exact agreement; confirmed `D4` under pre-locked rules.
4. **Published Report Internal Provenance (Not Re-Executed Against Raw Truth in §158/§95)**:
   - Recorded inside `abf75bf2` / `64f1a73a`: `_pdbx_poly_seq_scheme` exact (`A=365, B=365, C=93`; resolved `346/346` protein CA/heavy, `88` RNA C3'/C1'/heavy; `0` H stripped, `1` non-polymer stripped, `0` altloc/duplicate/modified; `filter_diff_vs_card2b_build_L97 = {only_stage1c: 0, only_card2b: 0}`); native PR interfaces `A:C` (`auth A:c`, `XZ`, `176` FP64 `<=5.0 Å` contacts) & `B:C` (`auth B:c`, `YZ`, `32`); `160` DockQ 2.1.3 calls (worker SHA `9bab551c...`), `80/80` primary valid, `80/80` `S_MAP_1` defined (`10/80` differ), `0/80` non-finite sanitized; `641,040` predicted atoms verified (`max_pred_fp32_round_err_A = 0.0`, `max_nat_fp32_round_err_A = 0.0`); `R2` byte-SHA verified only, never deserialized; `card2b_repro_audit = VERIFIED_MATCH` (`n_discrepancies = 0`, `card2b_repro_claim_blocked = false`, `perm_accidental_sat_le_18A`: `P1 pkt_04 = 0/5`, `P2 pkt_06 = 1/5`).

---

## 2. Grid Structure, Reuse Constraints & Descriptive Thresholds

- **3×2 Stratum × Draw Grid**:
  - `Clean`: `P1 = pkt_03` (`5/5` joint-complete; **native** reference restraint compatibility `C=5/5, W=0/5`), `P2 = pkt_01` (`5/5`; native `C=5/5, W=2/5`).
  - `PermNull`: `P1 = pkt_04` (`5/5`; native `C=0/5, W=2/5`), `P2 = pkt_06` (`5/5`; native `C=1/5, W=5/5`).
  - `Contam20`: `P1` and `P2` structurally unselected (`planned=1, selected=0, expected_cells=0`, `estimated = null`, NOT treated as observed zeros).
- **Cross-Packet Reuse & Non-Double-Counting Notice (Codex #2 §95.1)**:
  - Across all 22 packet-independent metrics, `C(pkt_01)` and `W(pkt_06)` reuse the exact same coordinate group and cancel algebraically on all `5/5` shared indices (`max_algebraic_residual = 0.0`) whenever jointly observed with equal weights. Consequently, the `P2` within-draw difference `C(pkt_01) - C(pkt_06)` and the reused packet contrast `C(pkt_06) - W(pkt_06)` are **exact sign-opposites** and **MUST NEVER be counted as two independent pieces of evidence**.
- **Descriptive CAPRI & Threshold Denominators (Codex #1 §158.2)**:
  - **2-PR-interface equal mean (`PR_DockQ_equal2`) across 90 protocol slots (80 unique slots)**: range `[0.015388, 0.047481]` (max `0.047480503` at `ug_15__pkt_06__C_B__s4`), **`0/90 >= 0.05`**, **`0/90 >= 0.23`** (CAPRI Acceptable), **`0/90 >= 0.49`**, **`0/90 >= 0.80`** (descriptive thresholds only).
  - **Individual PR interfaces under primary mapping (`80 × 2 = 160` interfaces; distinct from `160` DockQ mapping calls)**: max **`0.069681393`** (`ug_13__pkt_04__W_B__s2`, `A:C`), **`7/160 >= 0.05`**, **`0/160 >= 0.23`**.

---

## 3. Formal Quantitative Summary (`v2 + v2.1` Combined Rules)

### 3.1 Decision Tree (`D0–D5`)
- **`bucket = D4_DIRECTIONAL_NEGATIVE_OR_NULL`** (`missing_auxiliary_or_primary_reasons = []`):
  - Complete joint observations: Overall `20/20`, `Clean` `10/10`, within-draw `10/10`; `D0` not triggered.
  - Primary directional checks: `overall_cb_pos = False` (`-0.000571`), `overall_cw_pos = False` (`-0.000390`), `clean_cb_pos = False` (`-0.001452`), `clean_cw_pos = True` (`+0.000127`, 4 positive / 6 negative, leverage `7.9382`, all LOO cross zero), `within_draw_clean_minus_perm_pos = False` (`-0.001763`); `all_stability_pass = False`; `D1` fails and priority order routes to **`D4`** (`D3` explicit conjunction is also `False` since `clean_cb_pos = False`).
  - Internal RNA safety gates (`all_rna_pass = True`): `RNA_TM_C3p_Lnat` overall `C-B = -0.002739` / `Clean C-B = +0.002608` (both `>= -0.05`); `RNA_lDDT_C1p` overall `C-B = -0.000934` / `Clean C-B = +0.010149` (both `>= -0.05`).

### 3.2 Primary Endpoint (`PR_DockQ_equal2`) & Sensitivity Contrasts

| Stratum / Variant | Absolute Means (`U` / `B` / `C` / `W`) | Contrast (`complete`) | Pos / Tie / Neg / Miss (`tol=1e-12`) | Weighted Leverage | `LONO` / `LOPO` / Hierarchical `LOCO` |
|---|---|---|---:|---:|---|
| **L1 Overall (4 pkts, `20/20`)** | `0.023454` / `0.024389` / `0.023818` / `0.024208` | `C - B = -0.000571` (`pkt_01 +0.000180, pkt_03 -0.003084, pkt_04 +0.000664, pkt_06 -0.000043`) | `8 / 0 / 12 / 0` | `1.4541` | `LONO [-0.003779,+0.000979]` · `LOPO [-0.000982,+0.000267]` · **`LOCO [-0.001606,-0.000041]` (all `<0`)** |
| **L1 Overall (`C - W`)** | same | `C - W = -0.000390` (`pkt_01 +0.000680, pkt_03 -0.000426, pkt_04 -0.001590, pkt_06 -0.000222`) | `6 / 0 / 14 / 0` | `1.9495` | `LONO [-0.002282,+0.000626]` · `LOPO [-0.000746,+0.000010]` · `LOCO [-0.001438,+0.000283]` |
| **L1 Overall (`C - U` / `B - U`)** | same | `C - U = +0.000364` / `B - U = +0.000935` | `10/0/10/0` / `12/0/8/0` | `2.3075` / `0.3327` | `C-U`: all cross 0 · `B-U`: `LOPO/LOCO >0` |
| **L1 Blind `fixed_top1_idx_U = 2`** | — | `C - B = -0.006771` (`4/4` pkts `<0`) · `C - W = -0.004452` | — | — | Secondary pre-locked blind-index readout |
| **L1 `S_MAP_1`** | `0.023454` / `0.024389` / `0.023281` / `0.023808` | `C - B = -0.001108` · `C - W = -0.000527` | `8/0/12/0` · `6/0/14/0` | `0.7492` · `1.4403` | `C-B`: `LOPO/LOCO <0` · `C-W`: `LOPO <0` |
| **L1 `FixedM0` / `FixedM1`** | `C=0.021221` / `C=0.019509` | `M0 C-B=+0.003137, C-W=-0.000938` · `M1 C-B=-0.001704, C-W=-0.000053` | — | — | Fixed-mapping sensitivity flips `C-B` sign |
| **L2 `Clean` (`pkt_01,03`, `10/10`)** | `0.023454` / `0.024389` / `0.022937` / `0.022810` | **`C - B = -0.001452`** (`pkt_01 +0.000180, pkt_03 -0.003084`) | `4 / 0 / 6 / 0` | `0.7429` | `LONO [-0.003807,+0.000028]` · `LOPO [-0.003084,+0.000180]` · **`LOCO [-0.002642,-0.000461]` (all `<0`)** |
| **L2 `Clean` (`C - W`)** | same | `C - W = +0.000127` (`pkt_01 +0.000680, pkt_03 -0.000426`) | `4 / 0 / 6 / 0` | `7.9382` | `LONO/LOPO/LOCO` all cross zero (no stable gain or equivalence) |
| **L2 `Clean` `S_MAP_1`** | `0.023454` / `0.024389` / `0.022257` / `0.022622` | `C - B = -0.002132` · `C - W = -0.000365` | `4/0/6/0` · `4/0/6/0` | `0.5775` · `2.7609` | `C-B`: **`LONO/LOPO/LOCO` all `<0`** |
| **L2 `PermNull` (`pkt_04,06`, `10/10`)** | `0.023454` / `0.024389` / `0.024700` / `0.025606` | `C - B = +0.000311` · `C - W = -0.000906` | `4/0/6/0` · `2/0/8/0` | `5.3395` · `1.6763` | `C-W`: `LOPO <0` |
| **L2 Within-Draw `C(Clean) - C(PermNull)`** | `PR_DockQ_equal2` (`10/10`) | **`-0.001763`** (`P1 -0.003749, P2 +0.000222`; note `P2` is exact sign-opposite of `pkt_06 C-W`) | `4 / 0 / 6 / 0` | `0.5878` | **`LONO [-0.002350,-0.000056]` & `LOCO [-0.002229,-0.000883]` all `<0`** |

- Note on `D4` scope: Because Overall and `Clean` primary `C - B` have `LOCO` all negative while `LONO` and `LOPO` cross zero (and fixed-mapping `FixedM0` flips sign), `D4` is strictly a **pre-locked single-target directional negative/null readout**, NOT a claim of uniform statistically significant harm.

### 3.3 Background Fold, Assembly & Positioning Metrics (`U` / `B` / `All-C` / `Clean-C`)

> **Notation (Codex #1 §158.2 & Codex #2 §95.2)**: For all error/distance metrics (`RMSD`, `COM_Err`, `iRMSD`, `LRMSD`), a **positive** delta indicates **numerical increase (larger error / worse)**, and cell counts are reported strictly as **`升 / 平 / 降`** (increase / tie / decrease). Auxiliary metrics without pre-locked thresholds are reported numerically without upgrading to pre-locked fold-failure verdicts.

| Metric | `U` | `B` | `All-C` | `Clean-C` | `Clean C - B` (`10/10`, direction & LOO) | Within-Draw `C(Clean) - C(PermNull)` (`10/10`) |
|---|---:|---:|---:|---:|---|---|
| `Prot_lDDT_CA_equal2` (higher better) | `0.835319` | `0.835792` | `0.833377` | `0.833353` | `-0.002439` (`2升/0平/8降`; `LONO/LOPO/LOCO` all `<0`) | — |
| `Homodimer_CA_RMSD_A` (lower better) | `15.963067` | `15.685134` | `16.203052` | `16.136478` | `+0.451344 Å` (`7升/0平/3降`; `LONO/LOPO/LOCO` all `>0`, error increased) | — |
| `PP_DockQ` (higher better) | `0.182614` | `0.182677` | `0.177764` | `0.180069` | All-C `C-B = -0.004913` (`LONO/LOPO/LOCO` all `<0`) | — |
| `RNA_TM_C3p_Lnat` (higher better) | `0.186100` | `0.189545` | `0.186806` | `0.192153` | `+0.002608` (`5升/0平/5降`; `>=-0.05` gate PASS; `LONO/LOCO` cross 0) | `+0.010694` (`6升/0平/4降`; `LONO/LOPO/LOCO` all `>0`) |
| `RNA_Kabsch_RMSD_C3p_A` (lower better) | `23.528326` | `23.452757` | `22.947901` | `22.305565` | All-C `C-B = -0.504856 Å` (`7升/0平/13降`; all LOO `<0`) | — |
| `RNA_lDDT_C1p` (higher better) | `0.438001` | `0.424009` | `0.423076` | `0.434159` | `+0.010149` (`6升/0平/4降`; `>=-0.05` gate PASS; `LOPO/LOCO >0`) | `+0.022166` (`7升/0平/3降`; all LOO `>0`; `PermNull C-B = -0.012017`) |
| `RNA_COM_Err_C3p_A` (lower better) | `22.481105` | `22.551416` | `22.279624` | `23.235963` | `+0.684547 Å` (`6升/0平/4降`; `LOPO >0`, `LONO/LOCO` cross 0) | — |
| `RNA_Frame_RMSD_C3p_A` (lower better) | `41.522106` | `41.621847` | `41.328631` | `42.224751` | `+0.602904 Å` (`6升/0平/4降`; `LONO/LOPO/LOCO` all `>0`, error increased) | **`+1.792240 Å`** (`8升/0平/2降`; `LONO/LOPO/LOCO` all `>0`, error increased) |
| `PR_iRMSD_equal2` / `PR_LRMSD_equal2` (lower better) | `24.840` / `39.583` | `24.851` / `39.677` | `24.778` / `39.611` | `24.749` / `40.499` | `iR -0.101 Å` (crosses 0) · `LR +0.822 Å` (`7升/0平/3降`, all LOO `>0`) | — |

### 3.4 Unrestrained Masked `Fnat` (Exact `Fraction`) & Near-Zero Tolerance Record
- **Finding**: **未见一致的掩码外接触恢复** (no consistent recovery of unrestrained native contacts; sign differences across denominators are preserved verbatim, and `common_pm4` `B:C` denominators are tiny: `3` and `6`):
  - `common_pm2` `Clean`: `interface_equal C-B = -9/1472 (-0.006114)`, `C-W = -827/165600 (-0.004994)`; `pooled C-B = -361/230000 (-0.001570)`, `C-W = -947/115000 (-0.008235)`; within-draw `Clean-PermNull`: `interface_equal = -1423/331200 (-0.004296)`, `pooled = +1/920 (+0.001087)`.
  - `common_pm4` `Clean`: `interface_equal C-B = +1/26280 (+0.000038)`, `C-W = +37/26280 (+0.001408)`; `pooled C-B = -1/15800 (-0.000063)`, `C-W = +39/15800 (+0.002468)`; within-draw `Clean-PermNull`: `interface_equal = -29/10512 (-0.002759)`, `pooled = +29/15800 (+0.001835)`.
  - `own_pm2` Overall (4 pkts): `interface_equal C-B = -16913/5510400 (-0.003069)`, `pooled C-B = -61/67165 (-0.000908)`.
  - `own_pm4` Overall (4 pkts): `interface_equal C-B = +989/179520 (+0.005509)`, `pooled C-B = +1003/192920 (+0.005199)`.
- **Near-Zero Leverage Protection (`v2.1`)**: On `PermNull` `PR_fnat_equal2` `C - W` (and its joint-intersection copy), raw float mean is `1.5178830414797062e-18`, treated as zero under pre-locked `1e-12` tolerance -> `leverage_ratio = null (reason = "zero_net_mean")`.

---

## 4. Exploratory Post-Hoc Diagnostics & Mechanistic Boundaries (Non-Gating)

> The following clarifications and algebraic decompositions are **strictly post-hoc exploratory diagnostics** (they alter ZERO pre-locked gates and do NOT identify causal mechanisms among single-sequence RNA, homodimer conformation, restraint sparsity, or upper-bound width):

1. **Reconciliation with Stage-1 Blind Huber Readout (Codex #1 §158.3)**:
   - Under Stage-1 Closure (`L51–64` & Errata `v1.2`), the `CA–C1' <= 18 Å` Huber readout (`δ = 4 Å`, unit `Å²`) dropped **`53.68%` ONLY on `pkt_01` (`P2 Clean`: `45.856 -> 21.240 Å²`)**; the 4-packet overall drop was **`20.33987%`** (`9.14%` excluding `pkt_01`), while the other `Clean` packet `pkt_03` (`P1 Clean`) **increased `+0.66%`** (`62.186 -> 62.597 Å²`).
   - `5/5` satisfaction in `Clean` packets refers strictly to **native reference compatibility**. In predicted structures, overall mean satisfaction was only **`C = 1.175/5`** vs **`B = 0.750/5`** (`force=False` is soft trunk conditioning; Huber is a post-hoc readout, never claim predictions satisfied 5/5).
2. **`Clean C - B` Three-Term DockQ Algebraic Decomposition**:
   - `ΔPR_DockQ_equal2 = -0.001452216` decomposes into **`-0.001160038`** (`fnat/3`, ~80% of net drop) **`+ 0.000030402`** (`iRMSD` term) **`- 0.000322581`** (`LRMSD` term).
3. **Exact Squared-Error Decomposition on Matched RNA `C3'` Coordinates (`F² = T² + I² + G`, `G >= 0`)**:
   - Letting `F` = RNA frame RMSD after homodimer fit, `T` = RNA COM error, `I` = independent Kabsch RNA RMSD, and `G = F² - T² - I² >= 0` (extra cost of using the protein-frame rotation relative to free RNA rotation; conformation-dependent, not a pure rigid angle), per-slot squared expectations give for **`Clean C - B`**:
     `Δ⟨F²⟩ = +57.35073 Å² = +39.50342 (Δ⟨T²⟩) - 48.09780 (Δ⟨I²⟩) + 65.94511 (Δ⟨G⟩) Å²`.
   - Internal RNA squared error dropped (`-48.10 Å²`), yet total protein-frame squared error rose (`+57.35 Å²`) because COM (`+39.50 Å²`) and orientation/conformation residual (`+65.95 Å²`) increased.
4. **Homodimer Squared-Error Breakdown (`80` Unique Slots)**:
   - Mean squared homodimer CA error `263.72738 Å² = 156.10572 Å²` (independent per-chain fits, weighted by matched residues) `+ 107.62166 Å²` (shared-transform penalty). By native chain label (`A` / `B`), mean single-chain CA RMSD is `6.342 Å` / `16.434 Å` (`80/80` slots have `B > A`); because identical-chain mapping is swappable, this observation is NOT attributed to a fixed predicted copy or a specific hinge mechanism without further isolated decomposition.

---

## 5. Closure Status & Handoff

- **Stage-1C Formal Closure**: Both independent audit channels — **Codex #1 (§158, engineering, boundary, `nobody` byte-identical `--verify_bundle`, slot recomputation)** and **Codex #2 (§95, `CONVERGED`, full `1,192` summaries / `26,072` LOO / `40` exact macro fractions recomputation)** — independently verified `abf75bf2` / `64f1a73a` and confirmed **`D4_DIRECTIONAL_NEGATIVE_OR_NULL`** + **`STOP`** on the current `9N9C set u` `Boltz-2 force=False K=5/18 Å` recipe.
- **No Unapproved Execution**: This closure report grants ZERO authorization for new GPU runs, new reference access, or unsealing any other target; any Phase 5 Card #4 work requires its own explicit pre-locked design and sign-off.
