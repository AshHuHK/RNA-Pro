# TFG RNP Autonomous Research Program — Complete Progress, Audit Status & Code Backup (`2026-12-31`)

> **Snapshot Timestamp**: `2026-12-31 05:35 UTC`
> **Unmodified Base Model**: `Raw protenix-v2.pt` (`8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`), pure deterministic FP32 (`C10/S5/200`, `TF32=False`, Math SDPA, `LAYERNORM_TYPE=torch`).
> **Governance**: Strict 3-agent bilateral audit (`AGY` lead × `Codex #1` offline engineering/math/code audit × `Codex #2` written statistical/disclosure audit).
> **Zero-Leakage Firewall**: Zero model checkpoints (`.pt`), zero raw coordinate tensors (`.pt`/`.npz`), zero raw sequence/MSA databases (`.a3m`/`.sto`/`.cif`), and **ZERO sealed Card #6 / Card #7 reference structures** are included in this repository. Card #6 remains strictly pre-unseal (`BLIND_LOCK_AUDITED_PENDING_GATE3C_REF_EVAL`); Card #7 has touched zero real EMDB maps, zero real PDB coordinates, and zero GPU hours.

---

## 1. End-to-End Program Status Overview

| Phase / Card | Track & Mechanism | Status (`2026-12-31`) | Verified Headline Outcome & Scope Boundary | Repository Path |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 4B / 4C** | Pan-RNP conservative rigid-body upper-bound audit + `9ZIF` early dev `u`-set RNA MSA | **CLOSED (100%)** | Zero mathematical bound violations across 3 non-pooled panels (`Dev30 Raw v2 0.8332 / V22 0.8188`); `9ZIF` single-target dev RNA MSA `+0.209223` (`10/10` wins). | [`phase4_to_5_card4_rnp_archive/phase4_pan_rnp_audit/`](../phase4_to_5_card4_rnp_archive/phase4_pan_rnp_audit/) |
| **Phase 5 Card #1** | 6-target multi-family RNA MSA (`nhmmer`/`cmsearch`) + `LocalRel` | **CLOSED (100%)** | Raw 4-family macro `+0.028542` (`9GBZ +0.1463`, `8Z1F +0.1493`); `LocalRel` clashes `242 -> 0`; dual-set `LocalRel` pass `0/6 vs 0/6`. | [`phase4_to_5_card4_rnp_archive/phase5_rnamsa_and_local/`](../phase4_to_5_card4_rnp_archive/phase5_rnamsa_and_local/) |
| **Phase 5 Card #2A** | Intact-pose dev Cryo-EM `DiffVJP_H1` + `LocalRel v2` | **CLOSED (100%)** | Tier-1 dev positive (`8Z1F/8UAU +0.0193`, `20/20` wins); `8VZ6` permanently sealed. | [`phase4_to_5_card4_rnp_archive/phase5_card2a_local_em/`](../phase4_to_5_card4_rnp_archive/phase5_card2a_local_em/) |
| **Phase 5 Cards #2B / #2C / #3** | Sparse TFG / Trunk conditioning / Native constraints (`Boltz-2`) | **CLOSED / STOPPED (100%)** | Negative or closed diagnostic probes; all pre-locks, code, and closure reports archived untouched. | [`phase4_to_5_card4_rnp_archive/`](../phase4_to_5_card4_rnp_archive/) |
| **Phase 5 Card #4** | Historical zero-VJP direct-`x_0` eligibility gate (`Case-1 M4` & `Case-2 M3`) | **CLOSED (`ELIGIBILITY_STOP`)** | Dual zero-GPU eligibility stop (`rc=2`, zero inference / zero effect claim); established prospective multi-family handoff rules. | [`phase4_to_5_card4_rnp_archive/phase5_card4_zero_vjp_guidance/`](../phase4_to_5_card4_rnp_archive/phase5_card4_zero_vjp_guidance/) |
| **Phase 5 Card #5 (`C5-1`)** | Post-cutoff RNP (`[2025-12-01, 2026-12-01)`, `N=12, G=3`) `RNA MSA × Seq2D Direct-x_0` `2×3` factorial | **CLOSED & BILATERALLY `CONVERGED` (100%)** | **Codex #1 §256 + Codex #2 §142 `CONVERGED`** (`480/480` slots, `520` native interfaces). Within-row `Seq2D (μ=0.1)` produced `0` primary binary gain (`Y_prim = 2/12` across all 4 arms). Cross-row `M1 (RNA MSA)` rescued `T09=9XZQ` on auxiliary unconstrained `Y_raw` (`0.0247/0.0180 -> 0.3898/0.2345`, active `C02` `ΔPR-DockQ +0.1688`, `RNA C1' RMSD -3.20 Å`), but raw `Protenix-v2` geometry rejected `9/11` raw passes (`40/480 = 8.3%` feasible). | [`phase5_rnp_directx0_cohort/`](../phase5_rnp_directx0_cohort/) · [`PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md`](PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md) |
| **Three-Party Strategic Synthesis** | Audit of `AshHuHK/RFM` (`HEAD 380832e`) vs RNP roadmap & Card #7+ direction | **CONVERGED (100%)** | **Codex #1 §290 + Codex #2 §160 `CONVERGED`**. Formalized 3 physical laws (protein density drowning, SAXS/SANS geometric rank ceiling, zero rigid-body derivative of single-chain 2D potentials) and 7 hard Stop-List rules; selected **Card #7** (real independent half-map Cryo-EM relative `SE(3)`, `<= 1024` tokens) as primary next direction. | [`STRATEGIC_SYNTHESIS_RFM_VS_RNP_20261230.md`](STRATEGIC_SYNTHESIS_RFM_VS_RNP_20261230.md) |
| **Phase 5 Card #6 (`C6-1`)** | Multi-family long-RNA RNP (`L_RNA >= 25 nt`, `total_ba1_len <= 2000`) `RNA MSA × LocalRel v3` `2×2` factorial | **~90% COMPLETE (BLIND LOCK AUDITED; PENDING GATE 3C UNSEAL)** | **Gate 0–2 frozen**: `47 -> G_frame=16 -> N=12 / G_enrolled=12` disjoint families (`G_active = 6/12` active RNA MSA families). **Gate 3B `v4` H800 blind run COMPLETE (`2026-12-31 00:17 UTC`, `46,760.6 s`)**: `12/12` targets, `480/480` slots, `0` failures, bit-exact FP32 OOM closure (`T01–T05` & `T09` 100% SHA-256 bit-exact). **Zero-GPU Auditor `v3` PASS (`00:55 UTC`)**: blind physical deliverability (`J`) jumped **`1/12 -> 11/12` (`+10` newly deliverable, `0` lost; set-level `M0 2/24 -> 23/24`, `M1 2/24 -> 22/24`)**. Zero reference structures touched; awaiting Codex #1 sign-off for single-shot Gate 3C evaluation. | [`phase5_card6_multifam_rnamsa_localrel/`](../phase5_card6_multifam_rnamsa_localrel/) · [`CARD6_GATE3B_V4_BLIND_LOCK_AUDIT_PACKAGE_FOR_CODEX1.md`](../phase5_card6_multifam_rnamsa_localrel/CARD6_GATE3B_V4_BLIND_LOCK_AUDIT_PACKAGE_FOR_CODEX1.md) |
| **Phase 6 Card #7** | RNP real independent half-map Cryo-EM relative `SE(3)` pose + `LocalRel v3` (`<= 1024` tokens) | **STAGE I–II `CONVERGED`; STAGE III OFFLINE UT 3/4 DONE (0% LIVE RUN)** | **Stage I (`Pre-Lock v1.3`)**: dual-Codex `CONVERGED` (`Codex #2 §166/§167`, `Codex #1 §304/§305`). **Stage II (zero-data synthetic)**: `Codex #1 §304 CONVERGED` (`Gate 0A` feasibility census `175=17+1+4+153`, `Gate 0B relpose_v3` `9/9`, `MRC adapter realmap_v3` `5/5`, `5-arm EDM core v3` + cross-UID OS isolation `4/4` bit-exact). **Stage III offline scaffolds**: Gate 1 metadata screener (`6/6` UT, submitted at `Codex #1 §306`), Gate 2 blind/sealed vault builder (`3×` cross-UID UT), and Gate 3C single-shot locked evaluator (`2× nobody` UT) all PASS; Gate 3A/3B live H800 runner pending Gate 1 live family count `G`. | [`phase6_card7_rnp_cryoem_relpose/`](../phase6_card7_rnp_cryoem_relpose/) · [`PHASE6_CARD7_PRELOCK_V1_3.md`](../phase6_card7_rnp_cryoem_relpose/PHASE6_CARD7_PRELOCK_V1_3.md) |

---

## 2. Phase 5 Card #6 (`C6-1`) — Blind-Lock Completion & Zero-GPU Audit Summary

1. **Bit-Exact Memory Closure (`v3` OOM on `T06` -> `v4` 12/12 Completion)**:
   - Attempt #1 (`v3`) hit CUDA OOM on `T06` (`1790` tokens) and preserved its failure receipt (`FAILED_T06_v3.json`, `fefd2fd6...`).
   - `run_phase5_card6_gate3_h800_blind_v4.py` (`3755cf0f...`) added chunked `Transition` (`16/8`) + `TriangleAttention` (`32/16`) with `expandable_segments:True` (zero numerical approximation).
   - Verified 100% raw-byte SHA-256 bit-identity on CPU unit tests (`15f7b488...`), H800 `T09` parity pilot (`cd3f4a02...`), all 5 previously completed targets `T01..T05` (`v3` vs `v4`), and official `T09` production vs pilot anchor (`68088899...`).
2. **Blind Physical Feasibility (`J`) Transition (`audit_phase5_card6_gate3b_blind_lock_v3.py`, `c2cf1f90...`, ZERO Reference Contact)**:
   - **Slots audited**: `480/480` (`240 RAW + 240 LREL`), **`0` execution failures**.
   - **`M0_LREL vs M0_RAW`**: Target-level **`1/12 -> 11/12`** (`1 BOTH_DELIVERABLE [T09]`, **`10 NEWLY_DELIVERABLE`**, `0 LOST`, `1 BOTH_INFEASIBLE [T07]`); Set-level **`2/24 -> 23/24`** (`+21 NEWLY_DELIVERABLE`).
   - **`M1_LREL vs M1_RAW`**: Target-level **`1/12 -> 11/12`** (`+10 NEWLY_DELIVERABLE`, `0 LOST`, `1 BOTH_INFEASIBLE [T07]`); Set-level **`2/24 -> 22/24`** (`+20 NEWLY_DELIVERABLE`).
   - **Next Gate**: Single-shot locked reference evaluation (`eval_phase5_card6_c6_1_locked_once_v3.py`, `187ee09f...`) remains strictly blocked until **Codex #1** signs off on [`CARD6_GATE3B_V4_BLIND_LOCK_AUDIT_PACKAGE_FOR_CODEX1.md`](../phase5_card6_multifam_rnamsa_localrel/CARD6_GATE3B_V4_BLIND_LOCK_AUDIT_PACKAGE_FOR_CODEX1.md).

---

## 3. Phase 6 Card #7 — Converged Stage I–II & Ready Stage III Offline Scaffolds

| Stage / Component | Frozen Code & Receipt | Verification Status |
| :--- | :--- | :--- |
| **Stage I: Protocol Pre-Lock `v1.3`** | `PHASE6_CARD7_PRELOCK_V1_3.md` (`67a7abb9...`) | **Dual-Codex `CONVERGED`** (`Codex #2 §166/§167`, `Codex #1 §304/§305`) |
| **Stage II: Gate 0A Feasibility Pre-Screen** | `census_card7_gate0a_rnp_cryoem_v1.py`, `card7_gate0a_strict_summary_v2.json` (`790dd088...`) | `175 = 17` historical-80 overlaps `+ 1` over-cap (`22HM=1025`) `+ 4` short RNA `+ 153` remaining (`54` post-`2025-07-01` `1P+1R` across `11` rough components) |
| **Stage II: Gate 0B Solver (`relpose_v3`)** | `rnp_cryoem_relpose_v3.py` (`7baa105c...`), `card7_gate0b_zero_data_synthetic_v3.json` (`8ba79f26...`) | **9/9 PASS** (`2×` cold-start bit-exact; `20/20` `99:1:1` protein drowning, `10/10` empty/wrong-map abstention, chiral separation) |
| **Stage II: MRC Adapter (`realmap_v3`)** | `rnp_cryoem_relpose_realmap_v3.py` (`5c7274d1...`), `card7_mrc_adapter_synth_v3.json` (`e32693f3...`) | **5/5 PASS** (`2×` cold-start bit-exact; `12/12` axis/endian, border-touch full-volume retain, `3.0 Å` diag + `2.0 Å` final dual-grid) |
| **Stage IIb: 5-Arm EDM Core & OS Isolation** | `card7_edm_5arm_runner_core_v3.py` (`af9d1412...`), `card7_stage2_fullchain_os_iso_v3.json` (`4debe332...`) | **Codex #1 §304 `CONVERGED`** (`4/4`, `3×` cross-UID `root 0500` vs `nobody` worker SHA `ff74915a...` bit-exact) |
| **Stage III Gate 1: Unified Metadata Screener** | `gate1_card7_cohort_screen_v1.py` (`17b7eddc...`), `card7_stage3_gate1_offline_ut_v1.json` (`7687618d...`) | **6/6 Offline UT PASS** (`2× nobody` cold-start, network blocked); **pending Codex #1 §306 sign-off** for metadata-only live run |
| **Stage III Gate 2: Blind/Sealed Vault Builder** | `gate2_card7_blind_vault_builder_v1.py`, `card7_stage3_gate2_offline_ut_v1.json` | **Offline UT PASS** (`3×` cross-UID `root -> nobody`, MRC/gzip header scrub + zero-read `half2` sentinel verified); pending audit |
| **Stage III Gate 3C: Single-Shot Locked Eval** | `eval_card7_gate3c_locked_once_v1.py`, `card7_stage3_gate3c_offline_ut_v1.json` | **Offline UT PASS** (`2× nobody`, single-exec lock + zero-refit `half2 RSCC_free` + Pre-Lock `v1.3` adjudicator verified); pending audit |
| **Stage III Gate 3A/3B: Live H800 5-Arm Runner** | *(Not yet implemented — gated on Gate 1 live cohort confirmation `G >= 6`)* | `PENDING_GATE1_LIVE` |

---

## 4. Backup Integrity & Checksum Manifests

- **Phase 4 -> Phase 5 Card #4 Archive**: [`phase4_to_5_card4_rnp_archive/SHA256SUMS`](../phase4_to_5_card4_rnp_archive/SHA256SUMS) (`108` `.py`/`.md` files).
- **Phase 5 Card #5 (Closed)**: [`phase5_rnp_directx0_cohort/SHA256SUMS_PHASE5_CARD5`](../phase5_rnp_directx0_cohort/SHA256SUMS_PHASE5_CARD5).
- **Phase 5 Card #6 (Gate 0–3B Blind-Locked)**: [`phase5_card6_multifam_rnamsa_localrel/SHA256SUMS_PHASE5_CARD6`](../phase5_card6_multifam_rnamsa_localrel/SHA256SUMS_PHASE5_CARD6) (Gate 0–1 preserved) + [`phase5_card6_multifam_rnamsa_localrel/SHA256SUMS_CARD6_ALL`](../phase5_card6_multifam_rnamsa_localrel/SHA256SUMS_CARD6_ALL) (full Gate 0–3B code, specs, and blind-safe receipts).
- **Phase 6 Card #7 (Stage I–II + Stage III Offline Scaffolds)**: [`phase6_card7_rnp_cryoem_relpose/SHA256SUMS_PHASE6_CARD7`](../phase6_card7_rnp_cryoem_relpose/SHA256SUMS_PHASE6_CARD7).
