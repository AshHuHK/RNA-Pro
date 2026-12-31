# Phase 5 Card #3 Stage-1C Pre-Lock v2 Statistical Addendum v2.1 (`LOCO` Hierarchical Re-Estimation, Cancellation Scope, Weighted Leverage & Missing-Auxiliary Routing)

> **Binding Lineage**: Preserves `PHASE5_CARD3_STAGE1C_REF_DIAGNOSTIC_PRELOCK_v2.md` (`c9a3d3bd1705f4524cbeb0b157bbf53ea7ed0a11c4b8d2d58fdca55393a35c11`, `0444`) strictly unmodified and resolves **100% of Codex #2 §90** (and aligned Codex #1 §146.4) precision points. Cited jointly with `c9a3d3bd`; on any ambiguity below, this Addendum v2.1 governs. Freeze UTC: `2026-12-29T13:06Z` (strictly prior to any `Boltz-2` vs `9N9C` reference visibility or code execution).

---

## 1. Exact `LOCO` Hierarchical Packet-Equal Re-Estimation Rule (Resolving `§90` & `§146.4`)

- **Distinction Between Ordinary Missingness and Intentional `LOCO` Deletion**:
  - Ordinary missing/invalid cells follow the unchanged completeness rule (`complete_mean = null`; observed-subset mean reported separately with per-packet denominators).
  - By contrast, **Leave-One-Cell-Out (`LOCO`)** intentionally deletes one cell `(p*, s*)` to form a reduced planned grid (`19` cells overall; `9` cells on a `2`-packet stratum) and **re-estimates the EXACT SAME hierarchical packet-equal estimand** defined in v2 §5.1:
    1. Within the deleted packet `p*`: equal-weight mean over its `4` remaining cells (`÷ 4`);
    2. Within each untouched packet `p != p*`: equal-weight mean over its `5` cells (`÷ 5`);
    3. Across packets: equal-weight mean over all non-empty packets (`÷ 4` overall, `÷ 2` on a `2`-packet stratum).
  - *Never substitute flat `÷ 19` (`÷ 9`) pooled averaging for hierarchical packet-equal `LOCO`!*
- **Exact Regression Benchmarks Locked Into Synthetic Test `S9`**:
  1. **Benchmark 9a (`4×5` matrix, top-left `2×2` = `[[100, -20], [-20, 25]] / 1000`, zeros elsewhere)**:
     - Full hierarchical mean = `17/4000` (`0.00425`, unweighted raw sum = `85/1000`);
     - `LONO` min = `1/3200` (`> 0`), `LOPO` min = `1/3000` (`> 0`);
     - Deleting `(0, 0)`: unweighted remaining raw sum = `-15/1000`, flat `÷ 19` mean = `-3/3800`, **hierarchical packet-equal `LOCO` min = `-1/1000`** (`-1/500` on top 2 rows `2×5`); leverage ratio = `20/17`.
  2. **Benchmark 9b (Codex #2 §90 sharper weighting-flip matrix: top-left `2×2` = `[[100, -20], [-20, 42]] / 1000`, zeros elsewhere)**:
     - Full hierarchical mean = `51/10000` (`0.0051`, raw sum = `102/1000`);
     - Row-deletion sums = `22, 80, 102, 102 / 1000` (all `> 0`), col-deletion sums = `22, 80, 102, 102, 102 / 1000` (all `> 0`);
     - Deleting `(0, 0)`: flat `÷ 19` mean min = **`+1/9500 > 0`** (flat `÷ 9` on top 2 rows = `+1/4500 > 0`), whereas **hierarchical packet-equal `LOCO` min = `-3/20000 < 0`** (`-3/10000 < 0` on top 2 rows), proving `LOCO` sign-preservation strictly depends on exact packet-equal re-estimation!

---

## 2. Exact Scope of Cross-Packet Algebraic Cancellation, Weighted Leverage & Mean-Based Sign Tests

1. **Cross-Packet Algebraic Cancellation Scope (`v2 §5.2 L200–202`)**:
   - The identity `(M(C(pkt_01), s) - M(W(pkt_01), s)) + (M(C(pkt_06), s) - M(W(pkt_06), s)) == M(C(pkt_06), s) - M(W(pkt_01), s)` holds strictly at the matched-index level for packet-independent metrics; lifting it to an aggregate mean requires **both** cancelled entries (`C(pkt_01), s` and `W(pkt_06), s`) to be **jointly observed AND carry identical aggregate weight**.
   - Consequently, exact cancellation does **NOT** hold under missingness, single-cell deletion (`LOCO`), stratification separating `pkt_01` and `pkt_06`, unequal weighting, or packet-dependent masks (`own_pm2/pm4`).
2. **Weighted Single-Cell Leverage & Mean-Based Sign Threshold (`v2 §5.1 L194`)**:
   - For any estimand expressed as $\hat{\mu} = \sum_{(p,s)} w_{p,s}\,\Delta_{p,s}$ ($\sum w_{p,s} = 1$), single-cell leverage is computed directly from the **actual weighted contributions** $c_{p,s} = w_{p,s}\,\Delta_{p,s}$:
     - `max_abs_weighted_contrib = max |c_{p,s}|`, `estimand_mean = sum c_{p,s}`, `leverage_ratio = max_abs_weighted_contrib / |estimand_mean|` (`null + defined=False + reason="zero_net_mean"` whenever `|estimand_mean| <= 1e-12`).
     - On complete balanced grids ($w_{p,s} = 1/N$ identical for all cells), this equals `max |Δ_{p,s}| / |Σ Δ_{p,s}|`; whenever weights are non-uniform, unweighted raw sum is reported strictly as a descriptive auxiliary alongside the weighted estimand!
   - All strict `> 0` / `<= 0` sign judgements in `D0–D5`, `LONO`, `LOPO`, `LOCO`, and win/tie/loss operate strictly on the **hierarchical mean** (or individual cell difference for win/tie/loss) with pre-rounding tolerance **`1e-12`** — NEVER on raw sums!

---

## 3. Auxiliary Missingness Routing & Exact `D3` Boolean Specification (`v2 §1.1 L32–41`)

- **No Silent Pass/Fail on Missing Required Auxiliaries**:
  - Even if primary `PR_DockQ_equal2` cells are 100% complete (`20/20` overall, `10/10` on `Clean`), if ANY auxiliary quantity required by the decision tree (`Δ_RNA_TM_C3p_Lnat(C - B)` overall or `Clean`, `Δ_RNA_lDDT_C1p(C - B)` overall or `Clean`, or complete-pair within-draw `C(Clean) - C(PermNull)` `10`-cell mean) is missing/`null` (e.g., due to empty denominator or undefined metric), NEVER treat an unknown auxiliary as "passed" or "degraded" — route immediately to **`D0_UNDETERMINED_OR_INCOMPLETE`** with an explicit `missing_auxiliary_reasons` list!
- **Exact Priority-Ordered Boolean Specification (`D0 -> D1 -> D4 -> D2 -> D3 -> D5`)**:
  - `D0`: Layer-2 unavailable OR `Clean` stratum missing/incomplete OR any primary joint-intersection cell missing OR any required decision-tree auxiliary (`RNA_TM`, `RNA_lDDT`, within-draw `C(Clean)-C(PermNull)`) is `null`.
  - `D1`: Not `D0`, AND all overall + `Clean` `PR_DockQ_equal2` (`C-B`, `C-W`, `LONO`, `LOPO`, packet-equal `LOCO`), within-draw `C(Clean)-C(PermNull)` (`10`-cell mean), AND both overall & `Clean` internal RNA gates (`>= -0.05`) pass.
  - `D4`: Not `D0/D1`, AND `PR_DockQ_equal2(C - B) <= 0` on BOTH overall and `Clean`.
  - `D2`: Not `D0/D1/D4`, AND `Clean PR_DockQ_equal2(C - B) > 0` AND `Clean PR_DockQ_equal2(C - W) <= 0`.
  - `D3`: Not `D0/D1/D4/D2`, i.e., **`Clean PR_DockQ_equal2(C - B) > 0` AND `Clean PR_DockQ_equal2(C - W) > 0` AND (`any_stability_check_failed` OR `any_RNA_gate_failed`)**.
  - `D5`: Exhaustive catch-all for any remaining complete-data sign pattern (e.g., overall `C - B > 0` while `Clean C - B <= 0`).
