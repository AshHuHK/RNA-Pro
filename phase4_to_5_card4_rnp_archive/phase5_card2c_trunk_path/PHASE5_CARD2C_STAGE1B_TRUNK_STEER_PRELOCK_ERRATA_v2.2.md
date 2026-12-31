# Phase 5 Card #2C Stage-1b Pre-Lock Errata v2.2 (Prospective Per-Bin Floored-Spacing & 3-Way Probability Parity Amendment After `v2` & `v4` Technical Failures)

> **Cite Together with `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_v2.md` (`06c339b5...`) and `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_ERRATA_v2.1.md` (`3db4cb6e...`), Both Preserved Unmodified at `0444`**.
>
> **Post-Failure Disclosure, Non-Revocation & Attribution Boundaries (Per Codex #1 §119)**:
> - Two prior independent Step-2 H800 executions on `9N9C set u` are permanently preserved as **technical failures** (non-revoked, zero functional verdicts, all artifacts intact at `0444`):
>   1. **`v2` (`996bba92...`)**: `stage1b_9N9C_u_blind_locked/RUN_FAILED.json` (`1c7cb23a...`, external logs `d4f93d65...` & `2f34f69d...`, `555.906 s`, `rc=1`) — triggered legacy `1e-6` parity check (`1.1444091796875e-5` at L747).
>   2. **`v4` (`2a0fa3d5...`)**: `stage1b_9N9C_u_blind_locked_v4/RUN_FAILED.json` (`a56541fd...`, external logs `4767159a...` & `550a0a69...`, `971.948 s`, `rc=1`) — triggered `Errata v2.1`'s unscaled `5e-5` absolute bound at L4080 (`M2_PreCyc9_Row63` optimization end, before L4084; packet ID not logged in `v4` and NOT inferred from wallclock). Recorded extrema showed `act-R = 2.7130e-5` (`3.556` FP32 spacings at `ref=94.2039`), `full-R = 6.7809e-5` (`8.888` FP32 spacings at `ref=92.4557`), `act-full = 6.1035e-5` (`8.000` FP32 spacings at `ref=81.2525` & `78.6187`), max floored-norm `7.45281658e-7 <= 1e-5`, and `act-full` proxy probability diff `2.0980e-6`.
> - **Prospective Only — Zero Retroactive Validation**: This Errata v2.2 is explicitly adopted **after observing both technical failures**, does NOT retroactively validate `v2` or `v4`, and `v4`'s recorded extrema alone **cannot** retroactively verify all bins against the new per-bin local bound below.
> - **Attribution Limits**:
>   - `torch.equal` proves elementwise numerical equality (not standalone signed-zero bit patterns or dtype identity; Step 1 additionally asserts explicit `torch.float32` dtype on all operands).
>   - Exact GPU cuBLAS kernel selection was not instrumented, and neither semantic correctness of an identical index map nor all broadcast paths is proven by numerical parity alone.
>   - Recorded `ref_scale` extrema from `v4` do not establish the scale range of all unobserved rows.
>   - If any future execution fails under `v2.2`, execution stops immediately for audit; this errata grants **NO pre-authorization** for further widening.

---

## 1. Exact Narrow Scope of Amendment (`06c339b5` L79 Post-Opt Parity Check ONLY)

- **Strictly Unchanged**:
  - Optimization forward definition (`06c339b5` L78 active-pair slicing `logits_act[p] = linear(z_src[i_p, j_p] + v_p) + linear(z_src[j_p, i_p] + v_p)`), `τ = 3.0`, 200-step Adam, `Null192` / `Antisym` constructions, Cycle-9 capture, `StrictConditioningBundle v3`, Tier A (`22 + 44 = 66`) & Tier B guards, Gate R1 (`ss9/zz9 == 0.0`, `Base_U_Replay <= 1e-5`), Gate R2 (`<= 1e-5` on original 5 diffs and 6-field dual confidence diffs reported separately, quarantined from 20 slots), `GPU_CANCEL_TOL = 5e-4`, `SMOKE_CANCEL_TOL = 1e-5`, FP32 norm-match (`<= 1e-5`), 20-slot completeness, `ExclusiveRunPublisher` fail-closed rollback, and independent Site M1 / Site M2 functional stop gates.
- **Sole Amended Check (`06c339b5` L79 Active-Pair vs Full-`DistogramHead` Post-Opt Parity)**:
  Updated prospectively from `v2.1` to the **4-Step Per-Bin Floored-Spacing & 3-Way Probability Verification (`v2.2`)** below (per Codex #1 §119).

---

## 2. Four-Step Active-vs-Full Distogram Parity Verification (`v2.2`)

Let `x_ij_act = z_src[i_p, j_p] + v_p` and `x_ji_act = z_src[j_p, i_p] + v_p` (`[P, C_z]`, FP32) be the exact rounded FP32 operands passed to `distogram_head.linear` at optimization step 200, and let `z_edit = z_src + dz` (`[N_tok, N_tok, C_z]`, FP32) be passed to full `distogram_head(z_edit)`.

1. **Step 1 — Operand Dtype, Elementwise Equality, Symmetry & Mask Pre-Checks (Fail-Closed BEFORE Logits)**:
   - Assert explicit `dtype == torch.float32` on `dz, z_edit, x_ij_act, x_ji_act, logits_act, full_logits_edit`.
   - Assert `torch.equal(z_edit[ii, jj], x_ij_act)` AND `torch.equal(z_edit[jj, ii], x_ji_act)` (elementwise numerical equality on FP32 operands).
   - Assert `torch.equal(dz, dz.transpose(0, 1))` (exact symmetry).
   - Assert exact `0.0` on all entries of `dz` outside `{(i_p, j_p), (j_p, i_p) : p ∈ U_active}`.
   - Any violation aborts immediately before comparing logits (no fabricated numerical parity summary).

2. **Step 2 — Independent High-Precision FP64 Reference `R` (Unchanged from `v2.1`)**:
   - Promote `(x_ij_act, x_ji_act, W, b)` to FP64 on CPU and compute:
     $$R_p = \big(x_{ij,\mathrm{act}}[p]_{\mathrm{f64}} W_{\mathrm{f64}}^T + b_{\mathrm{f64}}\big) + \big(x_{ji,\mathrm{act}}[p]_{\mathrm{f64}} W_{\mathrm{f64}}^T + b_{\mathrm{f64}}\big) \in \mathbb{R}^{B}$$
   - Require `R_p`, `A_p = logits_act[p].double()`, and `F_{p,d} = full_logits_edit[d_idx(p)].double()` (`d ∈ {ij, ji}`) to be strictly finite; any non-finite value fails closed immediately.

3. **Step 3 — Per-(Pair `p`, Direction `d ∈ {ij, ji}`) Four-Part Residual & 3-Way Subset-Probability Gate**:
   - Define the per-pair floored infinity norm $S_p = \max\big(1.0, \|R_p\|_\infty\big)$ in FP64.
   - For each individual bin $b \in \{0,\dots,B-1\}$, define the **floored FP32 binade spacing** $h_{p,b}$ directly from FP64 $|R_{p,b}|$ (using `math.frexp(max(1.0, abs(R_{p,b})))` exponent minus 24, avoiding any prior FP32 rounding across a power-of-two boundary; near zero this is a floored spacing, NOT actual ULP):
     $$h_{p,b} = 2^{\lfloor \log_2(\max(1.0, |R_{p,b}|)) \rfloor - 23} = \mathrm{ldexp}(1.0, \mathrm{frexp}(\max(1.0, |R_{p,b}|)).\mathrm{exp} - 24)$$
   - Define the per-bin local limit $L_{p,b} = \max\big(5\times 10^{-5},\; 32\, h_{p,b}\big)$:
     - Note: `32` is an **engineering bound** (NOT a 256-dim dot-product rounding theorem). For $|R_{p,b}| < 16$, $L_{p,b} = 5\times 10^{-5}$ preserves the `v2.1` floor (avoiding false rejection of $2^{-17}$ near $|R|=1$); at $|R_{p,b}| \approx 92$, $L_{p,b} = 2.44140625\times 10^{-4}$; at $|R_{p,b}| = 0$ even when $S_p = 96$, $L_{p,b} = 5\times 10^{-5}$ still rejects $2^{-13}$ drift on small-magnitude bins.
   - For **every** `(p, d)`, **every** bin `b`, and **all three** residuals $E \in \{A_p - R_p,\; F_{p,d} - R_p,\; A_p - F_{p,d}\}$, require simultaneously:
     1. **Floored-normalized bound**: $|E_b| / S_p \le 10^{-5}$;
     2. **Standalone runaway absolute ceiling**: $|E_b| \le 5\times 10^{-4}$ (purely an absolute cap, conceptually independent of `GPU_CANCEL_TOL` which governs a different physical quantity and error source);
     3. **Per-bin floored-spacing local bound**: $|E_b| \le \max(5\times 10^{-5},\; 32\, h_{p,b})$.
   - **Three-Way Fixed-Mask Subset-Probability Gate**: Using the fixed proxy `bin_mask` (`center <= 18.0 Å`, bins `0..51`) and FP64 softmax, compute $q(A_p)$, $q(F_{p,d})$, and $q(R_p)$ for every `(p, d)`, and require all three pairwise differences:
     4. $|q(A_p) - q(R_p)| \le 10^{-4}$, $|q(F_{p,d}) - q(R_p)| \le 10^{-4}$, AND $|q(A_p) - q(F_{p,d})| \le 10^{-4}$.
     - Note: Checking all three pairs catches shared-direction drift (e.g., $R=(128,128)$ with both $A,F$ shifted by $(+2^{-12}, -2^{-12})$ where $|q(A)-q(F)|=0$ while $|q(A)-q(R)| \approx 1.2207\times 10^{-4} > 10^{-4}$). This is a post-opt final-logits diagnostic and does NOT prove whole-trajectory optimization or loss equivalence.

4. **Step 4 — Mandatory Parallel Reporting, Non-Sensitive Context & Verification Hygiene**:
   - Report in parallel on every check (and persist inside `RUN_FAILED.json["numerical_failure_summary"]` on any finite bound failure):
     - Non-sensitive `context: {packet_id, arm_id, site, is_r2_repeat}`;
     - `v2.2` overall & all 4 sub-gate booleans (`floored_norm_bound_passed`, `abs_cap_bound_passed`, `local_spacing_bound_passed`, `proxy_prob_bound_passed`);
     - Parallel legacy flags: `legacy_1e6_passed` (`act-full <= 1e-6`), `v2_1_abs_5e5_passed` (all 3 `<= 5e-5`), and `v2_1_full_passed` (`v2_1_abs_5e5_passed and floored_norm_bound_passed`);
     - For all 3 residuals (`act_minus_ref`, `full_minus_ref`, `act_minus_full`): `max_abs_err`, `max_floored_norm_err`, `max_local_ratio` (`max |E_b|/L_{p,b}`), and separate worst locations (`worst_abs_location`, `worst_floored_norm_location`, `worst_local_ratio_location`) with full scalar values (`pair_idx, direction, bin_idx, abs_err, floored_norm_err, floored_fp32_spacing_h, local_limit, local_ratio, spacing_multiple_e_over_h, act_val, full_val, ref_val, ref_scale`);
     - All 3 subset-probability diffs (`max_proxy_prob_err` + `worst_proxy_prob_location`) and centered-logit diffs (`centered_act_vs_full_max_abs_diff` + 3-way `max_centered_err`).
   - Retain all 8 formal Row63 + 1 quarantined R2 repeat parity audits (R2 strictly excluded from 20 summary slots), unit-scale CPU smoke enforcing `legacy_1e6_passed == True`, and `compute_r3_audit` independently re-verifying the raw numerical maxima/locations (not merely pre-stored booleans).
