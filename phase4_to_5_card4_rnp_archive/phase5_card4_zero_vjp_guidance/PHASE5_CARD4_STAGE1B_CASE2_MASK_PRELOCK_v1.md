# Phase 5 Card #4 Sub-Stage 1B Case-2 Pre-Lock v1: Comparison-Scoped Masks (`M3` / `R_W` / `M4`) After Case-1 `ELIGIBILITY_STOP`

> **Status**: **STANDALONE CASE-2 PROTOCOL FOR DUAL REVIEW (CODEX #1 ENGINEERING + CODEX #2 STATISTICAL/DISCLOSURE) — ZERO REAL REFERENCE READ, ZERO GPU, ZERO `1C`/`1D`/`0C`**
> **Governance Separation**: Codex #2 reviews written statistical and disclosure boundaries ONLY and NEVER authorizes engineering execution or reference access. Real Case-2 execution (`stage1b_real_v2`) requires separate explicit Codex #1 engineering authorization after both reviews converge.
> **Evidentiary & Post-STOP Provenance Disclosure (Mandatory)**:
> - **Case-1 (`stage1b_real_v1`) Permanently Closed as `ELIGIBILITY_STOP`**: Single-shot authorized real execution of `build_phase5_card4_stage1b_packets_v4.py` (`1f7083d757f759b1dc2ccc7a1511d8251d5b481d7cf88f6302f6cc98831286b0`) on `9ZIF` & `9N9C` terminated with `rc = 2` (`ERR_ELIGIBILITY_FAILED`), committing ONLY sanitized `stage1b_real_v1/RUN_FAILED.json` (`0444 0:0`, `262 B`, SHA `b8347e33d856505324751b5566eabdb74cebc8bf44a5e2f35851c38fff2bd8bc`) and external ledger `stage1b_real_v1_external_execution_ledger.json` (`0444 0:0`, `1,434 B`, SHA `0022ce62ec1c9bc4a3cd74d7b1ed0fa8737161f1b472cfd54af4c1a021b944e5`, `3.534105 s`, `refs_asm1` `0700 root:root` before/after, `nobody_isolation_readback` empty — no blind deliverables published, no inference occurred, NOT a model failure or zero-gain result). Case-1 is permanently preserved untouched and is NEVER overwritten or rescued.
> - **Explicit Post-STOP Provenance**: This standalone **Case-2 (`stage1b_real_v2`)** protocol is authored **AFTER observing Case-1's aggregate `ERR_ELIGIBILITY_FAILED` outcome**, without inspecting any per-target, per-packet, per-interface, or per-threshold denominator breakdown of Case-1 (`n_exposed_targets = 2` [`9ZIF`, `9N9C`], `n_unexposed_independent_targets = 0`). Relative to Case-2's own execution it is pre-locked before running Case-2; relative to Case-1 it MUST NEVER be described as original pre-visibility preregistration, independent blind validation, or remediation of Case-1.
> - **Co-cited Codex #1 §184 Analysis**: `p5_c4_stop184.py` (`817a2a87def6a0500f86c2ffed252e0b17ff6cd88deeb5daeb041d641d126ed5`) → `.{a,b}.txt` (`245875ce37d559e01db3317c08775e8f3f75e7717c552af084d3618f772a7848`) proves that moving from `M4` to `M3` establishes ONLY monotonic set inclusion (`R4 ⊆ R3`, `D3 >= D4`), NOT causal attribution of Case-1's stop, and a larger denominator does NOT guarantee higher `Fnat` or positive gain.

---

## 1. Exact Scope of Supersession & Unchanged Invariants

- **Prior Frozen Governance Chain (All Preserved Unchanged)**: `a7c9d5c0` (Stage-1 v1) → `185a5046` (Addendum v1.1) → `2d07f517` (Errata v1.2) → `92c86688` (1A Closure) → `5ac7a4e6` / `aa7da369` / `838ee3c6` / `5fdb4462` (1B Pre-Lock v1 + v1.1 + v1.2 + v1.3) → `b8347e33 / 0022ce62` (Case-1 `ELIGIBILITY_STOP`).
- **Sole Substantive Change (Synchronized Across `1B` & `1D`, Explicitly Superseding `2d07f517 §1.4` for Case-2 ONLY)**: Replacing the single 4-condition union eligibility mask (`M4`) with **comparison-scoped masks (`M3` for `{Clean, Contam20, PermNull}`, `R_W` for `Mismatch_W` own-mask descriptive Fnat, and `M4` retained as a 4-condition descriptive sensitivity table)**.
- **Strictly Unchanged Invariants (Zero Relaxation, Zero Target/Seed Gaming)**:
  - Exact same 2 exposed dev targets (`9ZIF`, `9N9C`; `n_unexposed = 0`; NEVER backfill `9H1K`), exact same reference paths/SHAs (`6340cb0c...`, `d9f51416...`), exact same manifest (`1b53fb46...`);
  - Exact same `P = 2` packets (`pkt_01`, `pkt_02`), `K = 5` restraints per condition, `d_max = 12.0 Å`, same-copy joint `C_build` (`<= 5.0 Å` heavy AND `<= 12.0 Å` centroid), all-copies `D_decoy_30A` (`>= 30.0 Å` both), two-pass cross-packet exclusion, AND exact same **`PHASE5_CARD4_STAGE1B_V1`** scientific condition seed domain (packet draws are **100% invariant** to mask separation — asserted byte-identically in synthetic tests!);
  - Exact same per-(target, packet) pooled eligibility thresholds (**`±2 >= 15`** AND **`±4 >= 10`**, counting `9N9C` `A:C` and `B:C` separately then summing without cross-copy deduplication);
  - **One-Shot Stop Rule**: If Case-2 (`stage1b_real_v2`) ALSO fails eligibility under `M3`, **STOP immediately and permanently** — NEVER drop a target/packet, lower `K`, lower thresholds, redraw seeds, or backfill `9H1K`.

---

## 2. Exact Comparison-Scoped Mask Definitions (`1B` & `1D` Synchronized)

For each `(target, packet)` and margin `m ∈ {2, 4}`, starting from the identical native scoring contact pool `S_native_5A(pa:ra)` (heavy-atom minimum distance `<= 5.0 Å` in FP64) with both-ends OR exclusion across all equivalent homodimer copies on `9N9C`:

1. **`M3` (`{Clean, Contam20, PermNull}` Common Mask — Eligibility Gate & `48`-Cell Series)**:
   - Excluded endpoints: `E3_prot(pkt) = union of prot endpoints in {Clean, Contam20, PermNull}`, `E3_rna(pkt) = union of rna endpoints in {Clean, Contam20, PermNull}` (`5..6` endpoints per side).
   - Retained contact set `R3(pa:ra, m) = {(p, r) ∈ S_native_5A(pa:ra) : all |p - ep| > m and all |r - er| > m}`.
   - **Case-2 Eligibility Gate**: EVERY `(target, packet)` (`4/4`) MUST satisfy `sum_{ifaces} |R3(pa:ra, 2)| >= 15` AND `sum_{ifaces} |R3(pa:ra, 4)| >= 10`.
   - **Evaluation Scope**: Applied identically to `Base`, `B_atom`, and `B_rigid` ONLY across the **`48` `M3`-series stratified contrast cells** (`2 targets × 2 sets × 2 arms × 3 conds {Clean, Contam20, PermNull} × 2 packets`). **`M3` MUST NEVER be applied to `Mismatch_W` and labeled "unrestrained"!**
2. **`R_W` (`Mismatch_W` Negative-Control Own-Endpoints Mask — Descriptive Secondary for `16`-Cell `W` Series)**:
   - Excluded endpoints: `EW_prot(pkt) = prot endpoints of Mismatch_W`, `EW_rna(pkt) = rna endpoints of Mismatch_W` (`5` endpoints per side).
   - Retained contact set `R_W(pa:ra, m) = {(p, r) ∈ S_native_5A(pa:ra) : all |p - ep| > m and all |r - er| > m}`.
   - **Evaluation Scope**: `Mismatch_W` (`16` cells = `2 × 2 × 2 × 1 × 2`) is an independent wrong-restraint stress test evaluated primarily on **full-interface `PR_DockQ_equal2` & atom-level geometry/clash degradation** vs fresh `Base`. When unrestrained `Fnat` is reported for `Mismatch_W`, it is uniquely computed on **`R_W` (`Mismatch_W` vs identically `R_W`-masked `Base`) strictly as a descriptive secondary summary**.
3. **`M4` (4-Condition Union Sensitivity Mask — Strictly Descriptive Across All 4 Conditions)**:
   - Excluded endpoints: union across all 4 conditions `{Clean, Contam20, PermNull, Mismatch_W}` (identical to Case-1's mask).
   - Retained contact set `R4(pa:ra, m)` satisfies the exact set-inclusion invariants **`R4 ⊆ R3 ⊆ S_native_5A`** and **`R4 ⊆ R_W ⊆ S_native_5A`** for every interface and `m ∈ {2, 4}` (asserted programmatically!).
   - Reported strictly as a **descriptive 4-condition common-support sensitivity table** (explicitly preserving any cells where `M4` fails `15/10` or has `denom == 0 -> UNDEFINED`).
4. **Strict Anti-Mixing Prohibition**:
   - **NEVER** subtract `Fnat` or hits across different mask supports (e.g., never compute `Fnat(Clean on M3) - Fnat(Mismatch_W on R_W)`!), and **NEVER** cherry-pick between `M3`, `R_W`, and `M4`!
   - Reused fresh `Base` coordinates (`(target, arm_id, coord_sha256, sample_idx)`) are evaluated independently under EACH mask (`M3`, `R_W`, `M4`), recomputing exact `hits`, `denom`, `(n_valid_Y, n_valid_Z, n_common)`, and `same_support_both_arms` per mask.

---

## 3. Statistical, Primary-Verdict & Chronological Look Disclosures (Codex #2 Alignment)

1. **Cell Counts & Unique Primary Verdict (Updated Joint Criterion Explicitly Disclosed)**:
   - Planned sample & cell accounting unchanged: `340` generated samples; `64` stratified contrast cells vs shared fresh `Base` (`48` `M3`-series + `16` `W`-series; `128` summary cells when `S=5` paired and secondary `Top-1` are both shown).
   - **Sole Primary Comparison (`8` cells = `B_atom(Clean) - Base`)**:
     - **Unique primary scalar (UNCHANGED from `2d07f517`)**: same-sample-index paired mean difference `mean_{s ∈ I_Y ∩ I_Z}(Y_s - Z_s)` on equal-interface macro **`PR_DockQ_equal2`** (`1`-interface `PR-DockQ` on `9ZIF`).
     - **Joint decision gate (UPDATED from `M4` to `M3` for Case-2)**: evaluated jointly with (a) same-support **`M3(±4)` pooled unrestrained `Fnat`** same-index paired difference (with per-interface `hits/denom`, equal-interface `Fnat`, `M3(±2)`, and `M4` sensitivity reported alongside), AND (b) non-worsening atom-level geometry hard gates (`cl15`, covalent bond breaks `>2.2 Å`, chiral inversions, 5-/6-ring piercing).
2. **All `Errata v1.2` (`2d07f517`) Statistical Safeguards Preserved Verbatim**:
   - Shared-`Base` contrasts MUST NOT be assumed statistically independent (nor positive correlation guaranteed);
   - `mean(Y) - mean(Z) == mean(Y - Z)` holds algebraically ONLY when `I_Y == I_Z != ∅` with identical normalized weights;
   - `n_common == 0 -> UNDEFINED / UNASSESSABLE`, `denom == 0 -> UNDEFINED`, `0 < denom < 5 -> LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY`, `n_rankable == 0 -> NO_RANKABLE_TOP1`, `all_infeasible_fallback` fails the geometry hard gate (descriptive only), `zero_hits (Fnat == 0)` and `no_positive_gain (ΔFnat <= 0)` reported as non-exclusive flags;
   - **Chronological Look / Design Event Ledger**: Historical pre-Stage-1 look count = **`UNKNOWN`**; Case-1 (`stage1b_real_v1`) aggregate `ERR_ELIGIBILITY_FAILED` (`b8347e33`, `2026-12-29T17:03Z`) explicitly recorded as a pre-Case-2 design-stage visible aggregate stop event.

---

## 4. Engineering Contract for `build_phase5_card4_stage1b_case2_packets_v1.py`

- Fixed non-overwritable real output root: `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/stage1b_real_v2` (Case-1 `stage1b_real_v1` permanently untouched).
- Inherits 100% of verified `v4` (`1f7083d7`) security/isolation guarantees: exact 10 external safe codes, `70/70` exhaustive failure commit, post-commit cleanup isolation (`N16`), CLI `_SafeArgumentParser` & committed-failure dual-stream parity (`N17`), single `O_NOFOLLOW` read of `9ZIF` (`6340cb0c`) & `9N9C` (`d9f51416`), `refs_asm1` `0700 root:root` before/after, post-read check before publish (`N15`), independent frozen `AUTHORIZED_REAL_EXPECTED_LAYOUTS`, and `0700` sealed vs `0755/0444` blind separation.
- Sealed manifest records ALL THREE mask denominator tables (`mask_M3_primary_3cond`, `mask_RW_mismatch_own`, `mask_M4_4cond_sensitivity`) per packet & per interface; zero-data `nobody` synthetic suite additionally verifies `R4 ⊆ R3`, `R4 ⊆ R_W`, `R3(±4) ⊆ R3(±2) ⊆ S_native_5A`, `R_W(±4) ⊆ R_W(±2) ⊆ S_native_5A`, identical two-arm support per mask, Case-1 `M4`-fail vs Case-2 `M3`-pass divergence, Case-2 `M3`-fail one-vote stop, AND **exact byte-identical packet draw compared to `v4` (`1f7083d7`)**!
