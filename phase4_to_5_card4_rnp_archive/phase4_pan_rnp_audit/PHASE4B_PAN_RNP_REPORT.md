# Phase 4B — Zero-GPU Pan-RNP Diagnostic & Mathematically Proven Conservative Rigid-Body Upper-Bound Audit

- **Date (UTC)**: `2026-12-28`
- **Artifacts**:
  - JSON report: `RFM_rnp_exec/phase4_pan_rnp_audit/phase4b_pan_rnp_report.json`
    - SHA-256: `a141e29826191c0e1a14a27e3fc825122e9f156af151eb3e959d15d75df2281a`
  - Bound worker: `RFM_rnp_exec/phase4_pan_rnp_audit/phase4b_bound_worker.py` (compiled `DockQ 2.1.3`, `SVDSuperimposer`, `format_alignment`)
  - Regression tests: `RFM_rnp_exec/phase4_pan_rnp_audit/phase4_regression_report.json` (4/4 synthetic tests PASS)
  - Companion errata: `RFM_rnp_exec/phase3_rnp_wetlab/final_locked_eval/CARD2_ERRATA_v1.1.md`
- **Compliance**:
  - `gpu_used_s = 0` (CPU only, wall `191.84 s`)
  - `h2_opened = false`
  - `late_touched = false`
  - **ZERO pooling** across model versions (`Raw protenix-v2.pt` vs `V22` vs `Protenix v0.5.0`) and **ZERO pooling** across overlap strata.
  - **ZERO mathematical bound violations** across all evaluated models (`obs_dockq <= Q_upper_strict + 1e-4` enforced by runtime assert).

---

## 1. Method: Conservative Rigid-Body Upper Bound (`Q_upper_strict`)

Replacing the retracted Card #2 Kabsch min-RMSD heuristic (disproved by 4 same-sample counterexamples in `CARD2_ERRATA_v1.1.md`), `Q_upper_strict` is computed for each native PR interface under **every valid equivalent BA1 chain map** (capped at 200; any target exceeding 200 maps is marked `undetermined`):

- `I_min = sqrt((N1 * rms1^2 + N2 * rms2^2) / (N1 + N2))` — exact least-squares lower bound on `iRMSD` over DockQ `BACKBONE_ATOMS` & `INTERFACE_THRESHOLD = 10.0 Å`.
- `L_min = min_R RMSD(pred_ligand_bb, nat_ligand_bb)` — exact lower bound on `LRMSD` over DockQ's shorter-chain ligand rule.
- `F_upper = greedy_clique_cover_size(conflict_graph) / nat_total` — exact upper bound on `Fnat` using triangle-inequality mutual-exclusion edges (`d1_min(i1,i2) >= d2_max(j1,j2) + 10.0 Å` or symmetric) over DockQ's exact `get_residue_distances` heavy-atom set.
- `Q_upper_strict = max_{valid chain_map} mean_{PR_ifaces} dockq_formula(F_upper, I_min, L_min)`.

Reference-superposed 2-group (`ref2`) and per-chain (`refc`) poses are reported strictly as **achieved witness poses** (with raw `< 2.0 Å` clash counts), NOT upper bounds.

---

## 2. Panel 1 — Card #2 (`Raw protenix-v2.pt`, 4 targets × 20 models, NON-POOLED)

| Target | Arm | Top-1 `u` Q (fnat) | Top-1 `v` Q (fnat) | Best-10 (tag) | `Q_upper_strict` (u / v) | `pool10` max `Q_up` | All-10 Proven `<0.23`? | `ref2` Witness (u / v, fnat, clashes) | `refc` (u / v) | `pL` / `rL` (u) |
|---|---|---:|---:|---|---:|---:|:---:|---|---|---|
| `8VZ6` | `U_pool10` | `0.3112` (`0.523`) | `0.2756` (`0.436`) | `0.3112` (`U_u_2`) | `0.5124` / `0.4955` | `0.5148` | **No** | `0.2642` (`0.302`, `cl=666`) / `0.2723` (`0.345`, `cl=601`) | `0.2988` / `0.2856` | `0.921` / `0.526` |
| `8VZ6` | `R_ind_pool10` | `0.0186` (`0.000`) | `0.0185` (`0.000`) | `0.0384` (`Rind_v_4`) | `0.4494` / `0.4434` | `0.4587` | **No** | `0.0306` (`0.005`, `cl=2402`) / `0.0285` (`0.000`, `cl=2378`) | `0.2305` / `0.2146` | `0.936` / `0.521` |
| `9N9C` | `U_pool10` | `0.0224` (`0.031`) | `0.0203` (`0.034`) | `0.0320` (`U_u_1`) | `0.2890` / `0.2641` | `0.3136` | **No** | `0.0377` (`0.034`, `cl=1145`) / `0.0246` (`0.009`, `cl=806`) | `0.0439` / `0.0280` | `0.849` / `0.462` |
| `9N9C` | `R_ind_pool10` | `0.0241` (`0.003`) | `0.0274` (`0.017`) | `0.0602` (`Rind_u_2`) | `0.2803` / `0.3004` | `0.3004` | **No** | `0.0333` (`0.026`, `cl=825`) / `0.0402` (`0.024`, `cl=1434`) | `0.0418` / `0.0413` | `0.848` / `0.430` |
| `9ZIF` | `U_pool10` | `0.0170` (`0.033`) | `0.0053` (`0.000`) | `0.0220` (`U_u_4`) | `0.5672` / `0.5629` | `0.6074` | **No** | `0.3258` (`0.000`, `cl=23`) / `0.3273` (`0.000`, `cl=420`) | `0.3258` / `0.3273` | `0.923` / `0.476` |
| `9ZIF` | `R_ind_pool10` | `0.0207` (`0.000`) | `0.0041` (`0.000`) | `0.0207` (`Rind_u_0`) | `0.5459` / `0.5517` | `0.5551` | **No** | `0.3258` (`0.000`, `cl=641`) / `0.3653` (`0.131`, `cl=323`) | `0.3258` / `0.3653` | `0.910` / `0.516` |
| `8ZQ9` | `U_pool10` | `0.0079` (`0.004`) | `0.0141` (`0.018`) | `0.0268` (`U_v_1`) | `0.1704` / `0.2082` | `0.2634` | **No** | `0.0387` (`0.000`, `cl=1462`) / `0.0765` (`0.079`, `cl=1220`) | `0.0387` / `0.0765` | `0.671` / `0.585` |
| `8ZQ9` | `R_ind_pool10` | `0.0159` (`0.000`) | `0.0287` (`0.031`) | `0.0368` (`Rind_v_4`) | `0.2244` / `0.3191` | `0.3191` | **No** | `0.0677` (`0.026`, `cl=1082`) / `0.0834` (`0.018`, `cl=2066`) | `0.0677` / `0.0834` | `0.697` / `0.558` |

**Key Panel 1 Findings**:
1. **0/4 targets** in Card #2 have `pool_all_proven_rigid_lt023 = True` under the mathematically valid conservative bound (`max Q_upper_strict` is `0.5148 / 0.3136 / 0.6074 / 0.2634` on `U_pool10`). On `8ZQ9`, the single Top-1 models `U_u_3` (`Q_up=0.1704`), `U_v_0` (`0.2082`), and `Rind_u_3` (`0.2244`) ARE individually proven `< 0.23`, whereas `pool10` still contains higher-bound samples (`0.2634` on `U`, `0.3191` on `R_ind`).
2. **`9ZIF` exemplifies `score_contact_mismatch_fnat0`**: protein is folded cleanly (`pL=0.923 / 0.915`), RNA is severely misfolded (`rL=0.476 / 0.482`, `RMSD ~50 Å`), `ref2 = 0.3258 / 0.3273` solely from small-ligand `LRMSD` while **`fnat = 0.000`**! Because `Q_upper_strict = 0.5672 / 0.5629` (not `< 0.23`) and `pL=0.923` with `rL=0.476`, `9ZIF` is the cleanest single-switch post-hoc mechanistic test case for enabling **RNA MSA** on `Raw protenix-v2.pt` (Conditional 4C).
3. On `8VZ6`, note that `U_u_2` (`obs=0.3112`) and `U_v_4` (`obs=0.2756`) exceed their own `ref2` witnesses (`0.2642 / 0.2723`) while sitting safely below `Q_upper_strict` (`0.5124 / 0.4955`) — directly reproducing and resolving the Card #2 errata counterexample.

---

## 3. Panel 2 — Dev30 Positive Calibration (`Raw v2` vs `V22`, 30 targets / 19 clusters, explicit BA1)

- **Purpose**: Positive calibration ONLY (`min Top-1 >= 0.400`, zero failures; NEVER pooled with `mid` panels).
- `Raw v2` 19-component macro: `DockQ = 0.83316` (`min = 0.42833`), `mean_rna_lDDT = 0.94686`.
- `V22` 19-component macro: `DockQ = 0.81177` (`min = 0.40003`), `mean_rna_lDDT = 0.91809`.
- **False positives of `proven_lt023`**: **`0 / 30` (Raw) and `0 / 30` (V22)**.

---

## 4. Panel 3 — Stage S2 Historical (`Protenix v0.5.0`, 9 non-viral DNA-free targets, STRICTLY SEPARATE)

> **Excluded**: viral `8ZMI` (`1`) and DNA-containing targets (`8`). NEVER pooled with Panel 1 (`Raw protenix-v2.pt`).

| Target | Stratum | Stoich | Top-1 Q | Best-10 Q | `Q_up` (Top-1) | `ref2` (fnat, cl) | `refc` | `pL` / `rL` | Active Diagnostic Tags |
|---|---|---|---:|---:|---:|---|---:|---|---|
| `7ZLQ` | `S2_NonOverlap_CellDerived` | `2P/4R` | `0.0379` | `0.0475` | `0.8882` | `0.0670` (`0.079`, `557`) | **`0.7636`** | `0.930` / `0.966` | **`within_group_assembly_gap`** |
| `8VUO` | `S2_NonOverlap_CellDerived` | `4P/2R` | `0.1091` | **`0.4960`** | `0.8787` | `0.2531` (`0.188`, `483`) | **`0.5982`** | `0.952` / `0.292` | **`reranking_opportunity`**, **`within_group_assembly_gap`** |
| `9CY7` | `S2_NonOverlap_CellDerived` | `1P/1R` | `0.5422` | `0.6065` | `0.6838` | `0.5969` (`0.757`, `76`) | `0.5969` | `0.929` / `0.748` | `already_hit_ge023` |
| `8Y9L` | `S2_NonOverlap_UnverifiedSource` | `1P/1R` | `0.0184` | `0.0360` | `0.4401` | `0.2153` (`0.192`, `707`) | `0.2153` | `0.815` / `0.638` | `inconclusive_rigid` |
| `8ZQB` | `S2_NonOverlap_UnverifiedSource` | `1P/1R` | `0.0160` | `0.0646` | `0.4304` | `0.2131` (`0.021`, `435`) | `0.2131` | `0.413` / `0.762` | `fold_limited_060`, `inconclusive_rigid` |
| `8VZ6` | `S2_Card2Overlap` | `2P/2R` | `0.0673` | **`0.2490`** | `0.4658` | `0.2541` (`0.336`, `535`) | `0.2066` | `0.921` / `0.466` | `reranking_opportunity` |
| `9N9C` | `S2_Card2Overlap` | `2P/1R` | `0.0313` | `0.0554` | `0.3087` | `0.0383` (`0.017`, `619`) | `0.0431` | `0.847` / `0.459` | `fold_limited_060`, `inconclusive_rigid` |
| `9ZIF` | `S2_Card2Overlap` | `1P/1R` | `0.0121` | `0.0339` | `0.5392` | `0.3240` (`0.000`, `461`) | `0.3240` | `0.905` / `0.564` | **`score_contact_mismatch_fnat0`**, `inconclusive_rigid` |
| `8ZQ9` | `S2_Card2Overlap` | `1P/1R` | `0.0221` | `0.0290` | `0.2552` | `0.1015` (`0.101`, `1570`) | `0.1015` | `0.692` / `0.558` | `fold_limited_060`, `inconclusive_rigid` |

**Key Panel 3 Findings** (strictly non-pooled from Card #2):
- On the 3 **non-overlap cell-derived** targets (`7ZLQ, 8VUO, 9CY7`), **none** is rigidly impossible (`Q_up = 0.684–0.888`)! Instead, **two distinct non-global-folding bottlenecks appear**:
  - `7ZLQ` (`2P/4R`): **both** protein (`0.930`) and RNA (`0.966`) fold accurately, yet `ref2 = 0.067` vs **`refc = 0.764`** — a pure **`within_group_assembly_gap`**!
  - `8VUO` (`4P/2R`): `Top1 = 0.1091` vs **`best10 = 0.4960`** (plus `refc = 0.5982`) — a strong **`reranking_opportunity`** despite poor RNA lDDT (`0.292`)!
- **0/9 targets** in Panel 3 have `pool_all_proven_rigid_lt023 = True` (`max Q_up = 0.258–0.904`).
- `9ZIF` reproduces the **exact same `score_contact_mismatch_fnat0` signature** (`ref2 = 0.3240, fnat = 0.000, pL = 0.905, rL = 0.564`) even under `Protenix v0.5.0`.

---

## 5. Honest Synthesis

1. **Retraction confirmed**: The Card #2 claim of "Two-Barrier Law / mathematically impossible rigid docking" is completely superseded. Across all 3 non-pooled panels, **0 targets** have all 10 sampled folds conservatively proven `< 0.23`.
2. **Concrete multi-regime failure taxonomy emerges**:
   - *Within-group multi-chain assembly gap* (`7ZLQ` v0.5.0: `pL=0.930, rL=0.966`, `ref2=0.067` → `refc=0.764`).
   - *Reranking gap* (`8VUO` v0.5.0: `Top1=0.109 → best10=0.496`; `8VZ6` v0.5.0: `0.067 → 0.249`).
   - *Single-chain RNA fold deficit + `fnat=0` score mismatch* (`9ZIF` in both Raw v2 and v0.5.0: `pL=0.91–0.92`, `rL=0.48–0.56`, `fnat=0.000` even under `ref2=0.325`).
3. **Next high-value test (Conditional 4C)**: Single-switch post-hoc mechanistic ablation on **`9ZIF`** (`Raw protenix-v2.pt`, SAME host, SAME protein MSA, SAME `u/v` seeds) turning **ON** real non-query Rfam RNA MSA (`9zif_rna_rfam_unpaired.a3m`, `509` rows via official Protenix `Nhmmer` + `hmmbuild` + `hmmalign`), paired with strict hard-clash-free `H1` `R-split` (using the verified Phase 4 regression fixes). Strictly capped at `<= 2,700 s` inside the remaining `3,070.25 s` of the `8.80 GPU-h` Week-1 schedule (`4,320 s` anomaly reserve untouched).
