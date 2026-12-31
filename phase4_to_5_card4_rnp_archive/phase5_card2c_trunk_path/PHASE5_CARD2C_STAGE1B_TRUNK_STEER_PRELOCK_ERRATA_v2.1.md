# Phase 5 Card #2C Stage-1b Pre-Lock Errata v2.1 (Prospective Numerical Verification Amendment After `v2` Technical Failure)

> **Cite Together with `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_v2.md` (`06c339b5...`, Preserved Unmodified `0444`)**.
>
> **Post-Failure Disclosure & Non-Revocation (Per Codex #1 §113)**:
> - The `v2` (`996bba92...`) Step-2 execution on `9N9C set u` (`stage1b_9N9C_u_blind_locked/RUN_FAILED.json` `1c7cb23a...`, external logs `d4f93d65...` & `2f34f69d...`, `555.906 s`, `rc=1`) is permanently recorded as a **technical failure** (`Active-pair logits parity failed: 1.1444091796875e-05/1.1444091796875e-05` at L747 > legacy `1e-6`). No functional verdict was produced, and the failure record is NOT revoked or altered.
> - This Errata v2.1 is explicitly disclosed as a **prospective numerical-verification amendment adopted AFTER observing the `v2` failure**. While independent synthetic FP32 tests (Codex #1 §113 `a8f1e5ec...`: 10-row vs 4096-row affine forward producing `1.1444e-5` at input scale `2`) support an FP32 reduction-order explanation, exact H800 cuBLAS kernel selection was not separately instrumented during the failed run.

---

## 1. Exact Narrow Scope of Amendment (L79 Post-Opt Parity Check ONLY)

- **Strictly Unchanged**:
  - Optimization forward definition (`06c339b5` L78 active-pair slicing `logits_act[p] = linear(z_src[i_p, j_p] + v_p) + linear(z_src[j_p, i_p] + v_p)`, preserving both linear biases and exact optimization trajectory);
  - ALL other pre-locked gates and tolerances: Gate R1 zero-edit replay (`ss9/zz9 == 0.0`, `Base_U_Replay <= 1e-5`), Gate R2 repeatability (`<= 1e-5` on original 5 diffs and 6-field dual confidence diffs reported separately), Gate R3 dynamic audit, entry-site Null192/Antisym cancellation (`<= 5e-4` GPU / `<= 1e-5` unit-scale CPU smoke), FP32 norm-match (`<= 1e-5`), hard `τ = 3.0` cap, Tier A (`22 + 44 = 66`) & Tier B guards, 20-slot completeness, and independent Site M1 / Site M2 functional stop gates.
- **Sole Amended Check (`06c339b5` L79 Active-Pair vs Full-`DistogramHead` Post-Opt Parity)**:
  Replaced by the **4-Step FP64-Anchored Dual-Bound Verification** below.

---

## 2. Four-Step Active-vs-Full Distogram Parity Verification (`v2.1`)

Let `x_ij_act = z_src[i_p, j_p] + v_p` and `x_ji_act = z_src[j_p, i_p] + v_p` (`[P, C_z]`, FP32) be the exact rounded FP32 operands passed to `distogram_head.linear` at optimization step 200, and let `z_edit = z_src + dz` (`[N_tok, N_tok, C_z]`, FP32) be passed to full `distogram_head(z_edit)`.

1. **Exact FP32 Input, Index, Mask & Symmetry Pre-Check (Fail-Closed BEFORE Logit Diffs)**:
   - Assert **`torch.equal(z_edit[ii, jj], x_ij_act)`** AND **`torch.equal(z_edit[jj, ii], x_ji_act)`** (bit-exact FP32 input identity);
   - Assert **`torch.equal(dz, dz.transpose(0, 1))`** (exact symmetry);
   - Assert exact **`0.0`** on all entries of `dz` outside `{(i_p, j_p), (j_p, i_p) : p ∈ U_active}`.
   - Any violation aborts immediately before comparing logits.
2. **Independent High-Precision FP64 Reference `R`**:
   - Promote the exact rounded FP32 operands `(x_ij_act, x_ji_act, W, b)` to FP64 and compute independently:
     $$R_p = \big(x_{ij,\mathrm{act}}[p]_{\mathrm{f64}} W_{\mathrm{f64}}^T + b_{\mathrm{f64}}\big) + \big(x_{ji,\mathrm{act}}[p]_{\mathrm{f64}} W_{\mathrm{f64}}^T + b_{\mathrm{f64}}\big) \in \mathbb{R}^{B}$$
   - `R` is labeled explicitly as a **high-precision FP64 reference** for the rounded FP32 inputs (not an exact mathematical ground truth of unrounded real arithmetic).
3. **Per-(Active Pair `p`, Direction `d ∈ {ij, ji}`) Dual Residual Gate**:
   - For each active pair `p ∈ {0..P-1}` and each direction `d ∈ {ij, ji}`, let `A_p = logits_act[p].double()`, `F_{p,d} = full_logits_edit[d_idx(p)].double()`, and `R_p = R[p]` (`B`-dim FP64 vectors; all required finite).
   - Define the three residual vectors:
     - `E_act_ref = A_p - R_p` (active slice vs FP64 reference),
     - `E_full_ref = F_{p,d} - R_p` (full `DistogramHead` slice vs FP64 reference),
     - `E_act_full = A_p - F_{p,d}` (active slice vs full `DistogramHead` slice).
   - Define the per-pair floored reference scale `scale_p = max(1.0, max_b |R_p[b]|)`.
   - Require for **EVERY** `(p, d)` and **ALL THREE** residuals `E ∈ {E_act_ref, E_full_ref, E_act_full}`:
     - **Absolute bound**: `max_b |E[b]| <= 5e-5`, **AND**
     - **Floored-normalized bound**: `max_b |E[b]| / max(1.0, max_b |R_p[b]|) <= 1e-5`.
4. **Mandatory Parallel Reporting & Failure/Publish Hygiene**:
   - Always report alongside the v2.1 result: (a) the legacy `<= 1e-6` boolean (`legacy_1e6_passed`), (b) all three max absolute and max floored-normalized errors, (c) the exact argmax location `(pair_idx, direction, bin_idx)` and scalar values `(act_val, full_val, ref_val, ref_scale)` at the worst error point, and (d) centered-logit (`C E`) and `P_proxy_le18` difference diagnostics.
   - Unit-scale CPU synthetic smoke continues to verify `legacy_1e6_passed == True` (`<= 1e-6`).
   - On failure, diagnostic error summaries report numerical parity metrics ONLY (no raw coordinates or input tensors).
   - In `ExclusiveRunPublisher`, any exception before `commit_0444()` completes (including failures during `PUBLISH_MANIFEST.json` writing or `chmod 0444`) removes `PUBLISH_MANIFEST.json` along with all partial files and leaves ONLY `0444` `RUN_FAILED.json`.
