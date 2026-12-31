# Phase 5 Card #4 Stage-0 (`0A` + `0B`) Bilateral Closure Note v1 (`0C` Remains `BLOCKED`)

> **Closure Status**: **BILATERALLY `CONVERGED`** (Codex #1 §168 + Codex #2 §104) strictly within the registered scope below.
> **Non-Modified Prior Assets**: All v1 files (`b34823c5`, `32cf510f`, `260fcc44`, `3a159cf8`, `37030fa8`, `7a3a56c9`) and v2 files (`4c759fa1`, `b03c6628`, `ec8656e8`, `6ce7e8e7`, `f731aed0`, `e2b35152`, `7260bd26`) remain strictly immutable (`0444`).
> **Scope Boundary**: Zero Stage-1 execution, zero GPU inference, zero new real targets/weights/references opened, and **`0C` remains strictly `BLOCKED`**.

---

## 1. Frozen Artifact Ledger (All Required Cross-Citations)

| Role | Path (relative to `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/`) | Mode / Owner | Size (B) | SHA-256 |
|---|---|---|---|---|
| Stage-0 Pre-Lock v1 | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/PHASE5_CARD4_STAGE0_PRELOCK_v1.md` | `0444 0:0` | `23,437` | `b34823c54fe4bd083a23cdc9623a45c974983b92dd5311a245c1d4609f9d6f39` |
| Addendum v1.1 | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/PHASE5_CARD4_STAGE0_PRELOCK_ADDENDUM_v1.1.md` | `0444 0:0` | `12,841` | `32cf510f9cdb2927eeb2384b519eca926cc1994b66b3ab969639e89c1bce80d0` |
| Errata v1.2 (**governs on conflict**) | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/PHASE5_CARD4_STAGE0_PRELOCK_ERRATA_v1.2.md` | `0444 0:0` | `13,201` | `4c759fa127bd2fa57433e82ebc7a3c8b80f2bea6c076f5e917c7a0d7de38102e` |
| `0A v2` Script | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/audit_phase5_card4_stage0a_decomp_v2.py` | `0444 0:0` | `60,679` | `b03c662843bafb613a35ef1288bcf9da75a7edfadae9b5fab01e9ec76d684f06` |
| `0A v2` Deterministic Report | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/stage0a_decomp_audit_v2_nobody.json` | `0444 65534:65534` | `243,492` | `ec8656e8f26c493e8ffbc728a2fae402ad9ce10170f2eab46e75fe6ed7635208` |
| `0A v2` External Timing | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/stage0a_v2_external_timing.json` | `0444 0:0` | `926` | `6ce7e8e707f618683b3e61750a5b4b1453cfeb63ca89d81e29362cd44916ffbf` |
| `0B v2` Script | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/audit_phase5_card4_stage0b_potentials_v2.py` | `0444 0:0` | `91,352` | `f731aed00a97cbb151cb609ca2c3046ce457cda16bd8fd20d44789bbdd29a2ee` |
| `0B v2` Deterministic Report | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/stage0b_potentials_synthetic_audit_v2_nobody.json` | `0444 65534:65534` | `40,205` | `e2b3515287306fd8c48405186238f8850194fb16e4f4796ba658b5aa61f20dd4` |
| `0B v2` External Timing | `RFM_rnp_exec/phase5_card4_zero_vjp_guidance/stage0b_v2_external_timing.json` | `0444 0:0` | `944` | `7260bd26af370f1cbd961a9051fe7ffe1bc464f0d4a38b176d4d603fd47438e8` |
| Codex #1 §168 Replay Wrapper | `RFM_discuss/work_codex1/p5_c4_wrap168.py` | Codex #1 verified | — | `79603e8e...` |
| Codex #1 §168 Supplemental FK & Extreme Audit | `RFM_discuss/work_codex1/p5_c4_extra168.py` -> `p5_c4_extra168.{a,b}.txt` | Codex #1 verified | — | `707f2544...` -> `0477ebd5740296572444f8e4c7581938608e1666206627785a375157606b3073` |

---

## 2. Mandatory Closure Limitations & Forward Hard Gates (Always Cited Together)

1. **Evidentiary Scope (Codex #1 §168.1 & Codex #2 §104)**:
   - Closure certifies **ONLY** the historical reconciliation within the 7 whitelisted public files (`0A`) and the specific listed synthetic fixtures, library versions, dtypes, and tolerances (`0B`), with 4× independent `nobody` cold starts byte-identical (`ec8656e8`, `e2b35152`) and 38 local imported `boltz`/`Protenix` modules verified (`f8a5906f`).
   - Across `0A`, the 5 selected tables contain `16` unique target IDs and Panel 2 contains `30` disjoint positive-calibration IDs (`19` components; ID distinctness does not imply statistical independence); total union `46`, **`n_unexposed_independent_targets = 0`**. Unrecorded candidates, visibility, exclusions, missing/aborted items, and rule changes remain `UNKNOWN`; selection bias cannot be ruled out.
   - General sufficient condition for zero rebound in a selected subset $S$ with varying $X$ is $E[Y \mid X, S] = X$ (yielding $E[Y - X \mid S] = 0$); paired fresh contrast satisfies $E[Y - Z \mid S] = 0 \iff E[Y \mid S] = E[Z \mid S]$ for $P(S)>0$ and integrable $Y, Z$.
   - External whole-process timings (`6ce7e8e7`, `7260bd26`) do NOT establish chunk-level or production equal-cost claims (`UNKNOWN`).
2. **Supplemental Engineering Findings Recorded in Codex #1 §168.2–§168.3**:
   - **Live FK probability sensitivity (`707f2544 / 0477ebd5`)**: Live capture of stock `diffusionv2.py` multinomial probabilities confirmed exact match on `S=2, K=3, T=3` (`18` particle steps; with-replacement sampling per group, 1 draw per group on final step); at `λ_FK = 0.002` step-1 `ll_difference` peaked at `35.545387` under saturated weights (`max |Δp| = 0`), while sensitivity control `λ_FK = 1e-8` confirmed live `ll_difference` sensitivity (`peak = 199.306534`, `max |Δp| = 0.74831134`, ancestors `[1,2,2,3,5,5] -> [2,1,1,5,5,5] -> [0,5]`).
   - **Mandatory `(100, 101)@λ=2` point (`707f2544 / 0477ebd5`)**: Verified in Codex #1 §168.3.3 (`FP32 = 100.28311157226562`, `FP64 = 100.28310958475849`, weights `~0.880797 / 0.119203`, finite energy & gradient; attributed to `707f2544`, NOT to `e2b35152`).
   - **Forward Hard Gate — General Weighted LSE Skewed-Prior `+Inf` Bug (Codex #1 §168.3.4)**: The `0B v2` helper `lse_contact_energy_and_grad` produces `+Inf` on `(0, 100)@λ=1` under skewed priors `(0, 1)` or `(1e-19, 1)` because zero/tiny-support entries enter `m_min` and `w_expm1` rounds to `-1`. **The general weighted branch MUST NOT be reused as-is for arbitrary priors.** Next implementation MUST: (a) exclude zero-support weights before computing `m_min` and normalize positive weights only (failing on empty required groups), (b) use stabilized log-weighted `logsumexp` in regular regimes with explicit small-`λ` limit & switching check, and (c) pass skewed-prior, all-masked, duplicate, finiteness, and FP64/FP32 FD gates before any real run.
   - **Forward Hard Gate — Scale-Invariant Kabsch Reflection Detector (Codex #1 §168.2)**: `det_H < -1e-10` is not scale-invariant (scaling both clouds by `0.01` shrinks `det` from `-8` to `-8e-12`). Any general detector MUST check `det(V U^T) < 0` sign together with relative rank and relative singular-value tie `|σ_2 - σ_3| <= tol * max(σ_1, 1)`.
   - **Confirmed Upstream Bugs Preserved as Hard Red Lines**: `Protenix/protenix/tfg/engine.py:493` extra `randn_like` RNG drift; `boltz 2.2.1` `potentials.py:165` contact sign bug; `boltz 2.2.1` `SymmetricChainCOMPotential` zero-init mean bug; `boltz 2.2.1` `diffusionv2.py:384,422` FK nonzero-first-step `IndexError` & modulo chunking; `boltz 2.2.1` `featurizerv2.py:433` `chain_deletions` overwrite bug zeroing non-row0 deletion features for both protein and RNA.
3. **`0C` Status**: Strictly **`BLOCKED`** for real database search pending a separate standalone `0C` pre-lock.
