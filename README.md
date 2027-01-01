# RNA-Pro: RNA & RNP All-Atom Structure Prediction with Zero-MSA 2D Priors, Calibrated Pairwise Ranking, and Training-Free Guided Diffusion

[![hpolish_rna V4](https://img.shields.io/badge/hpolish__rna_V4--RidingH-CONDITIONAL_PASS_(11%2F11_Group_Probe%E2%89%A4raw_%7C_0.0%C3%85_Prot_Drift)-brightgreen.svg)](campaign3_hpolish_v4_20270101/reports/CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](#license)
[![TFG RNP Card 6](https://img.shields.io/badge/TFG_RNP_Card--6-CLOSED_CONVERGED_(J_1%E2%86%9211%2F12_%7C_Y__prim_1%E2%86%923%2F12)-brightgreen.svg)](docs/TFG_RNP_STATUS_AND_BACKUP_20261231.md)
[![TFG RNP Card 7](https://img.shields.io/badge/TFG_RNP_Card--7-v1.3_G%3D0_%7C_Card--7B_v2.0_G%3D1_CLOSED_(Option_B)-brightgreen.svg)](phase6_card7_rnp_cryoem_relpose/PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT.md)
[![TFG RNP Card 8](https://img.shields.io/badge/TFG_RNP_Card--8-Stage_I_%26_II_CONVERGED_(OFFICIAL__SEALED__PASS)_%7C_Stage_III_Gate_0A_RC6_(Codex1_CONVERGED)-brightgreen.svg)](phase7_card8_sparse_loc_scattering/PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md)
[![V3 Full-Cutoff Stage 1](https://img.shields.io/badge/V3_Stage--1_2xH800-Step_580%2F3500_(ckpt__0500_PASS)-brightgreen.svg)](docs/RNAPRO_V3_FULL250630_STATUS_AND_BACKUP_20261231.md)
[![Stage 2 Audit](https://img.shields.io/badge/Stage--2_W17d-Codex__2_%C2%A7393_Zero--Blocker_PASS-blue.svg)](rnapro_v3_full250630/docs/codex2_verdicts/VERDICT393.md)
[![Wave-2 Status](https://img.shields.io/badge/Wave--2_6xH800-Step_757--864%2F1050_(3x_Zero_Warnings)-blue.svg)](docs/RNAPRO_V3_PROGRESS_AND_FLAGSHIP_REPORT_20261229.md)
[![Evaluator](https://img.shields.io/badge/Wave--2_Evaluator-wave2__eval__v3_(Dual--Codex_GO)-brightgreen.svg)](rnapro_v3/wave2_eval_v3/VERIFICATION_REPORT_V3.md)

> **Strict Scientific Discipline & Zero-Leakage Firewall**:
> - Base checkpoint: `protenix_base_20250630_v1.0.0.pt` (`e850a6b1...`, strict pre-cutoff `<= 2025-06-30` + verified `1,692`-PDB template ban `5c735cfe...`).
> - All formal evaluations enforce pure deterministic FP32 (`TF32=False`, Math SDPA, `LAYERNORM_TYPE=torch`), `C10/S5/200` (`f0`) / `C10/S10/200` (`f2` blind `infer`), and cryptographic `SHA256SUMS` verification.
> - **`f1_locked_confirm`, `D_2025H2_Untouched70`, `E=2026`, `Sealed71`, `Lockbox`, `MC-BlindTest`, and `Rfam 15.1` remain strictly sealed/excluded.**
> - *(Model checkpoints `.pt`, raw coordinate `.npz`, and sealed evaluation data are intentionally excluded via `.gitignore`.)*

---

## Live Update (`2027-01-01 07:25 UTC`) — `hpolish_rna` (`HpolishV4-RidingH`) Standalone Release + RNA–Small-Molecule/Ion & G4 Three-Campaign Closure (`CONVERGED §1–§63`)

Three strictly `2021-09-30`-cutoff, zero-sealed-touch 3-agent campaigns (`agy_lead × codex_a × codex_b`, dual H800 FP32 deterministic) have converged with full SHA-256 verification:

- **Campaign 3 — Production Package [`hpolish_rna/`](hpolish_rna/README.md) & FoldBench End-to-End Validation (`CONDITIONAL PASS`, [`CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md`](campaign3_hpolish_v4_20270101/reports/CAMPAIGN3_HPOLISH_RNA_V4_RELEASE_REPORT_20270101.md))**:
  - Zero-upstream-edit installable CLI (`pip install --no-deps ./hpolish_rna`; `python -m hpolish_rna polish --in pred.cif --out pred_polished.cif --mode v4_allh --device cpu --pb off --probe off --audit-json receipt.json`).
  - **Differentiable Explicit Riding-Hydrogen `HpolishV4-RidingH`** (single first-principles recipe locked on W0 only, zero re-tuning) solved the Campaign 2 all-H Probe gap, achieving **`RNA Reduce/Probe <= raw`** across all **11/11** dev/blind/FoldBench strata while preserving 100% of existing `<2.0 Å` valid Top-1 hits (`v2` W0 `151→96`, `v1-def` W0 `172→93`; blind `Confirm-4` `168→105 / 247→241`; blind `X-Ray-4` `213→166 / 274→235`; blind `D2` `66→48`; FoldBench primary monomers `249→194 / 273→222`) and fixing Campaign 1's `6XJQ_A K2` counterexample (`14/37 → 0/0`).
  - **Direct Official Protenix `.cif` FoldBench Validation (`54` native `.cif`s, `216` CLI runs, `3,008` SHA-256 files PASS)**: `0` execution errors, bit-exact repeat, `302,148` non-coordinate lines preserved, `90,024` frozen protein atoms `0.0 Å` drift, `4.2–4.7 s/structure` on CPU. Primary monomers `0→6/6` safe (`PASS`); primary RNPs `v2` `0→5/5` Top-1 (`14/15` all-seed, Probe `33→18`) and `v1-def` `0→2/5` (`12/15` all-seed, Probe `78→65`, `ΔInterface lDDT15 = -0.000135 / -0.000025`, `Fnat` unchanged → `CONDITIONAL`, ship with `receipt.json`; does not replace legacy G4 `HpolishV2`).
- **Campaign 2 — RNA–Small-Molecule Ligand & Non-G4 RNA–Ion × RFM/TFG (`CONVERGED §56`, [`OVERNIGHT_RNA_LIGAND_ION_RFM_TFG_REPORT_20270101.md`](rna_ligand_tfg_20270101/reports/OVERNIGHT_RNA_LIGAND_ION_RFM_TFG_REPORT_20270101.md))**:
  - Exposed official Protenix `has_clash=0/96` blind spot (`59/96` real `<2.0 Å` clashes under PoseBusters 0.7.1 + all-atom audit); `HpolishV3.1` lifted `v2` Top-1 full safety `2/16 → 16/16` (`v1-def` `2/16 → 14/16`) and rescued `100% (4/4)` geometric `<2 Å` Top-1 hits on both hosts (`v2 1→4/16`, `v1-def 2→4/16`, `ΔPLI = -0.0003..-0.0020`).
  - Decisively falsified (`KILL`) blind zero-leak `RFM-PurePre21 + TFG` (dose ratio `1.0000 ± 4e-8`), both late (`94..159`) and early+mid (`20..159`) Oracle 2D-TFG (`0/9` & `0/6` `<2 Å`), Oracle Pocket-Footprint TFG (`0/9`), `K=3` Route B reranking, and fixed `2×Mg²⁺` co-folding (non-G4 D2 safe ion F1=`0.000`).
- **Campaign 1 — RNA G-Quadruplex × Protenix × TFG (`CONVERGED §40`, [`FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md`](g4_tfg_20261231/reports/FINAL_REPORT_RFM_PROTENIX_G4_TFG_20261231.md))**:
  - `protenix_base_default_v1.0.0 + 2×K⁺` (zero TFG + `HpolishV2`) replicated `17/30` rings & `6/12` complete safe G4 paths across `5/5` seeds (with honest disclosure of non-G4 `8K30_A` `+6.79 Å` degradation and Oracle TFG `0/3` KILL on `8EYU_A/8F0N_A`).

---

## Live Update (`2027-01-01 00:20 UTC`) — TFG RNP Program (`Phase 7 Card #8 Stage II Gate 0B BILATERALLY CONVERGED -> Stage III Gate 0A Codex #1 §397 Offline CONVERGED; RC6/v6 Final Delta Dispatched`)

See the consolidated TFG RNP progress & cryptographic backup report: **[`docs/TFG_RNP_STATUS_AND_BACKUP_20261231.md`](docs/TFG_RNP_STATUS_AND_BACKUP_20261231.md)** · Three-party RFM-vs-RNP strategic synthesis: **[`docs/STRATEGIC_SYNTHESIS_RFM_VS_RNP_20261230.md`](docs/STRATEGIC_SYNTHESIS_RFM_VS_RNP_20261230.md)**.

- **Phase 7 Card #8 (Sparse Interface Localization × Conditional Scattering `SAXS/SANS` × Active Minimal-Reading Disambiguation) — STAGE I PRE-LOCK `v1.0` & STAGE II `Gate 0B` BOTH BILATERALLY `CONVERGED` (`OFFICIAL_SEALED_PASS`: `Codex #1 §387` + `Codex #2 §225`); ENTERING STAGE III `Gate 0A` OFFLINE DESIGN**:
  - Frozen official Stage II report: [`PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md`](phase7_card8_sparse_loc_scattering/PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md). Following dual-Codex `CONVERGED` on `RC7 / v7` (`Codex #1 §385` + `Codex #2 §223`), froze verbatim [`PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md`](phase7_card8_sparse_loc_scattering/PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md) (`2c35f557...`), all 4 `v7` modules, and [`card8_gate0b_official_manifest_v1.json`](phase7_card8_sparse_loc_scattering/card8_gate0b_official_manifest_v1.json) (`6e35b9fd...`) (`0o444 0:0`), generated a fresh unseen `0o700 0:0`-vaulted seed commitment (`ns_sha256 = 3aa0e274...`, plaintext strictly excluded from logs/GitHub), and executed **single-shot `--mode official_sealed`** (`612.1 s`, `COMPLETED_ONCE_PASS`, `4,314` isolated single-task `nobody` subprocesses incl. `4,006` pure-stdlib zero-NumPy `0B-3` calls, `TESTED_ROOT_VAULT_EACCES_PASS`, `global_gate0b_pass = true`; public immutable ledgers & redacted audit copy in [`gate0b_official_sealed_v7_out/`](phase7_card8_sparse_loc_scattering/gate0b_official_sealed_v7_out/)):
    - **Section 1**: `11/11` PASS; **Gate 0B-1**: `L1_ana 20/20`, `L1_het 20/1/0 (net +19/+20)`, `L1_uncov 10/10`, `L1_ce 7/7`, `L2_2a 20/20`, `L2_2main 20/0/0 (net +20/+20, cov 20/0/0)`, `L2_ce 8/8` (diagnostic `L1_1b` transparently retains `1` `n_unique_wrong` at `idx=18` accompanied by contamination; `L2_2b` `0` unique wrong); **Gate 0B-2**: `Joint 20/20 (6 equal-Rg + 14 hinge) vs S_loc 0 vs Scram 0` (`0/20` single-center, `q_hold mean = 1.8861`), `G2_ce 5/5`; **Gate 0B-3**: `ana 20/20 (net +11.875)`, `main 20/20 (sum_p_i=7.125, net +12.875)`, `pi1 6/6`, `4a/4b/4c 6/6`, `prob_stress 19/20 (decoder_exactness_errors = 0)`. **Codex #1 (`§387`) & Codex #2 (`§225`) both signed `CONVERGED`**, permanently closing Stage II (`Gate 0B`).
  - **Stage III (`Gate 0A` Real-Evidence Metadata-Only Registry, Stratification, & Exact Power Census — Codex #1 `§397` Offline `CONVERGED` on `RC5/v5`; `RC6/v6` Final Delta Closing Codex #2 `§235` Dispatched: `Codex #1 §398` & `Codex #2 §236`)**: Under [`gate0a_real_evidence_census/`](phase7_card8_sparse_loc_scattering/gate0a_real_evidence_census/), Codex #1 (`§397`) signed offline **`CONVERGED`** on `RC5/v5` (`30` paired scripts, `27,648` joint nested `E2 ⊆ E1` solves, `85,787` witnesses, `1,092` framework reconciliations). Preserving `RC1/v1`–`RC5/v5` untouched, `RC6 / v6` ([`PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC6.md`](phase7_card8_sparse_loc_scattering/gate0a_real_evidence_census/PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC6.md) `1574693e...`) closes Codex #2's final two `§235` items: (a) embeds an independent `8×8` bitmask brute-force verifier directly inside `u25` across all `216` joint `(E1, E2)` cases (`joint_bf_mismatches = 0`, counts `{'X': 4, '00': 132, '01': 75, '02': 5}`, bit-exact match to Codex #2's independent gold-standard ASCII SHA-256 `863120a6...`), and (b) strengthens `route_gate0a_question` with full witness & control-bound self-consistency checking (`_validate_witness_self_consistency` catching all 6 missing/contradictory credential cases in `u26`). Verified **`26/26` (`u1..u26`) PASS across `3×` cold starts (`2× nobody + 1× root`, bit-exact `det_payload_sha256 = 401e81b7...`, kernel `seccomp-BPF EPERM` offline, zero live network/real data/GPU)**; live CLI locked closed pending separate dual-Codex live authorization.

- **Phase 5 Card #5 (`C5-1`, `RNA MSA × Seq2D Direct-x_0`) — CLOSED & BILATERALLY `CONVERGED` (`Codex #1 §256` + `Codex #2 §142`)**: `12/12` targets (`480/480` slots, `520` interfaces) locked-once evaluated ([`docs/PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md`](docs/PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md)); `Seq2D (μ=0.1)` yielded `0` primary binary gain (`2/12` across all 4 arms), while `M1 (RNA MSA)` rescued `T09=9XZQ` on unconstrained `Y_raw` (`0.025/0.018 -> 0.390/0.234`, `C02 ΔPR-DockQ +0.1688`), revealing raw geometry feasibility (`40/480 = 8.3%`) as the primary bottleneck.
- **Phase 5 Card #6 (`C6-1`, Multi-Family Long-RNA RNP `<=2000 tok` × `RNA MSA × LocalRel v3`) — CLOSED & BILATERALLY `CONVERGED` (`Codex #1 §335` + `Codex #2 §184`)**: `N=G=12` disjoint families (`G_active=6`, `480/480` slots). Sole original locked primary receipt (**`Option A: eval_v4`**, `14fc0ce3...`, `D=2/3`, `0/8` flips + `4 ??` due to `worker_v2` dict-order bug) preserved untouched alongside offline `seccomp-BPF` bugfix addendum (**`Option B: addendum_v7`**, `4e981849...`, `D=1`, `480/480` complete, 0-ULP reconciliation on all `320/320` original PR interfaces & `480/480` `J`): **primary `M1_LREL vs M0_LREL` yielded `0/12` net binary flips (`3/12` pass [`T03, T09, T10`] vs `3/12`)**; **`LocalRel v3` raised physical deliverability `J` from `1/12 -> 11/12` and delivery-inclusive `Y_prim` from `1/12 -> 3/12` (`+1/6`, rescuing `T03, T10` with `Y_raw=1`), with all `R1–R4` regression monitoring alarms clear** (not a non-inferiority proof); descriptive `G_active=6` (`60` paired slots from `6` targets, high target heterogeneity led by `T08`): `PR-DockQ +0.0178`, `RNA C1' RMSD -2.20 Å`, `intrachain BP F1 +0.0477`. Jointly read [`PHASE5_CARD6_C6_1_OPTION_B_ADDENDUM_V7_REPORT.md`](phase5_card6_multifam_rnamsa_localrel/PHASE5_CARD6_C6_1_OPTION_B_ADDENDUM_V7_REPORT.md), [`ERRATUM_V1`](phase5_card6_multifam_rnamsa_localrel/PHASE5_CARD6_C6_1_OPTION_B_ADDENDUM_V7_ERRATUM_V1.md) & [`NOTE`](phase5_card6_multifam_rnamsa_localrel/PHASE5_CARD6_C6_1_OPTION_B_ADDENDUM_V7_ERRATUM_V1_NOTE.md).
- **Phase 6 Card #7 (`Pre-Lock v1.3`) & Card #7B (`Pre-Lock v2.0`) — BOTH PERMANENTLY CLOSED & 3-PARTY `CONVERGED`**:
  - **`Card #7 (Pre-Lock v1.3)`** closed at Stage III Gate 1 `v7` with **`G = 0, EMPTY_ESTIMAND`** (`Codex #1 §339` + `Codex #2 §188`), disclosing `UFAM_0001` whole-PDB percolation (`3,340/3,893`) and EMDB REST v2 `spacing` incompatibility on `9U47 / EMD-63833` ([`emd63833_schema_probe_v1/`](phase6_card7_rnp_cryoem_relpose/emd63833_schema_probe_v1/)).
  - **`Card #7B (Pre-Lock v2.0)`** ([`PHASE6_CARD7B_PRELOCK_V2_0.md`](phase6_card7_rnp_cryoem_relpose/PHASE6_CARD7B_PRELOCK_V2_0.md), `fda23a4f...`, `S1: 1P+1R <= 1024`, entity-level `R2 = S(H) ∪ S(P(S(H)))`, live-informed 3-map EMDB QC) executed Stage III Gate 1 `v7` ONCE metadata-only (`13:03–14:04 UTC`, `3,671.4 s`, `COMPLETED_VERIFIED`, zero coords/maps/GPU; prior failed `v5` preserved untouched separately). Under all four rules (`R1–R4`), realized cohort is **`G = N = 1`** (`9U47 / EMD-63833`, `503 tokens`, `3.4 Å`, `C1`, from the `149`-entry `v1.3` intersection; breaking `UFAM_0001` added `0` newly eligible entries; `half_map_raw_status = UNKNOWN` -> `POSITIVE_RAW_EVIDENCE` sensitivity `G = 0`; `9U47` RNA shares `RF00026` with historical `9J8P`, `5` `<10 nt` historical RNAs unscreened; `mismap = UNIDENTIFIED_NO_DERANGEMENT`). By **3-Party Option B Closure** (`Codex #1 §359–360` + `Codex #2 §197–198`, frozen report [`PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT.md`](phase6_card7_rnp_cryoem_relpose/PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT.md) `ea672fe2...`), `Card #7B` is **permanently closed at Gate 1** with Gate 2/3/3C permanently **`UNEXECUTED`** (zero backfill, zero `S2`, zero pooling with `v1.3`).

---

## Live Update (`2026-12-31 05:25 UTC`) — `RNA-Pro V3 (<= 2025-06-30)` Full-Cutoff Training, Reports & Zero-Blocker Code Backup

See the complete live status report & cryptographic manifest: **[`docs/RNAPRO_V3_FULL250630_STATUS_AND_BACKUP_20261231.md`](docs/RNAPRO_V3_FULL250630_STATUS_AND_BACKUP_20261231.md)** · Full audited backup tree: **[`rnapro_v3_full250630/`](rnapro_v3_full250630/)** (`511` files, `SHA256SUMS = f5cab846...`, `0` secrets, `0/1,399` banned PDBs, `100%` `py_compile` & `bash -n` PASS).

- **Stage 0 Complete (`RFMcoFold-v4` + `Per-Chain RNA TBM v2` + `RNet2 s-only`)**: Full `<= 2025-06-30` pool (`8,515` assemblies / `6,107` RNA chains), 5 calibrated `RFM-v4` teachers (`fold0..3` OOF + `full 24k`), and `Per-Chain RNA TBM v2 (pool_k=20)`.
- **Stage 1 Official `2× H800` DDP Live (`Step 580 / 3,500`, `RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL`)**: Cleanly continued from verified `ckpt_step_0250` (`d7bfb246...`) under approved `RNet2 s-only` guardrail amendment (`warn=0.40`, `hard_stop=0.75`); **`150/150` overlap steps (`251..400`) & `3,498` slot receipts bit-exact** (Codex #2 `§387/§391/§393`); **`ckpt_step_0500` verified PASS (`b521916f...`)**; latest `step 580` (`loss=1.9521`, `clash=9e-6`, `gn_rn=0.0049`, `post400_max_ratio=0.2787`, `0` warnings `>= 0.40`). Per-step metrics CSV (`Steps 1..580`) and launch scripts included in [`rnapro_v3_full250630/stage1_flagship_ddp/`](rnapro_v3_full250630/stage1_flagship_ddp/).
- **Stage 1.5 Research Branches Sealed (`Node C Wave-1`)**: `1.5A crop=640`, `1.5B A35 pool_k=20`, `1.5C ConfidenceHead` 250-step dry-run + CPU bank, `V1-0630` internal baseline, and `W14b` audit archived under [`rnapro_v3_full250630/stage1_5_research_branches/`](rnapro_v3_full250630/stage1_5_research_branches/).
- **Stage 2 Legal MSA & Zero-Blocker Code Closure (`W15/W16/W17a–d`, Codex #2 `§393` PASS)**: `W15` Tier-1 legal RNA MSA (`3.80% -> 92.12%`, `655/711`, `ArchiveII 100%`), `W16` `10,000`-entry `Rfam 15.0` distillation + deep legal MSA + `10,744` `RFM-v4 Full` bindings, `W17a` zero-leak ban cross-attestation + AF3 v3.0 `2024-11-05` `rnacentral_active.fasta` GCS byte-exact provenance (`6c33f15c...`), and `W17d` (`W14c_S2FIX391_W17D`, `1,937` tests `0` fail, `0` remaining code blockers; Stage 2 production on HOLD pending approved dual-H800 `512/512` 3-step dry-run per `NEXT393.md`).

---

## Live Update (`2026-12-29 23:07 UTC`) — RNA-Pro V3 Full Progress & Reports

See the full live Chinese & technical report: **[`docs/RNAPRO_V3_PROGRESS_AND_FLAGSHIP_REPORT_20261229.md`](docs/RNAPRO_V3_PROGRESS_AND_FLAGSHIP_REPORT_20261229.md)**

### 1. Wave-2 3-Node 6×H800 Controlled Training (`step 250 / 500 / 750` Dual-Codex Triple Zero-Warning Pass)
- **Live Steps**: `Node A (1a-V2A + RibonanzaNet2)` **`840/1050`** (`80.0%`) · `Node D (1a-V2A, pure zero-MSA)` **`864/1050`** (`82.3%`) · `Node C (1a-Ctrl, w_clash=0.10)` **`757/1050`** (`72.1%`) — `0` NaN, peak VRAM `36–37 GiB`, `review315(250/500/750)` **`warnings = []`** (receipts in [`docs/wave2_convergence_receipts/`](docs/wave2_convergence_receipts/review_750.json)).
- **75%-Mark Matched-Slot Signals (`501..750`, `2,000` slots / `266` independent `comp_id`)**:
  - `A (1a-V2A + RNet2)` vs `D (1a-V2A)`: `ΔQ = -0.00133` (median `-0.00100`, **`171/250 = 68.4%`** steps; `266`-comp equal-weighted `ΔLoss = -0.00232`, `156/266`); latest `751..840` hits **`63/90 = 70.0%`** (median `-0.00110`, `Q = 2.508`); EMA/live drift tightened cleanly (`host 0.000265`, `rnet2 0.00368`, 12 RFM heads `min cosine ≥ 0.996`).
  - `D (w_clash=5.0)` vs `C (w_clash=0.10)`: training `raw_clash` ratio tightened across all 3 quarters (`0.9924 → 0.9833 →` **`0.9650 [-3.50%]`**, `701..750: -4.06%`). Final selection waits for unified `step 1,050` EMA evaluation on `f0_dev_screen (99/39)`.

### 2. Verified Engineering & Research Breakthroughs (All Included in This Repo)
1. **Long-Complex `L > 4096` (`7u5d/7u5e`) Root-Cause & Dual-Codex-Approved Safe Evaluator ([`rnapro_v3/wave2_eval_v3/`](rnapro_v3/wave2_eval_v3/VERIFICATION_REPORT_V3.md), [`diagnostics/long_conf_7u5d/`](diagnostics/long_conf_7u5d/DIAG_REPORT_7U5D.md))**:
   - Identified PyTorch `2.7.1+cu126` CUDA `vectorized_layer_norm_kernel` `uint32` index wrap-around at `[4104, 4104, 256] = 2^32 + 16,793,600` causing exactly `16,793,600` deterministic tail `NaN`s in `DiffusionConditioning.prepare_cache`.
   - `wave2_eval_v3` (`GO_EVAL_WAVE2_V3`) delivers `prepare_cache_safe(row_chunk=256)` (`0 NaN`, `18.115 GiB` on `L=4104`), sparse RNA-only injection (`96.4 GiB -> <5 MiB`), protein-gated `PreDiff` (`ctx["g"]`, real `step-250` EMA `24/24` `max=4.77e-7` & bitwise `0.0` parity on `4xw7/1biv/5z9x`), single-owner `z_diff` CPU offload (`8.03 GiB` freed), and full `guard315 (32+5)` + `bank317 (9/9)` locks.
2. **Zero-MSA `RFMcoFold-v3` Sliding-Window `L > 512` Domain-Routed Solution ([`REPORT_RFM_LONG_WINDOW.md`](rnapro_v3/rfm_v3_long_window/REPORT_RFM_LONG_WINDOW.md), [`REPORT_LONG_GLOBAL_VIENNA.md`](rnapro_v3/rfm_v3_long_window/REPORT_LONG_GLOBAL_VIENNA.md))**:
   - On `20` `578..1,530 nt` `inner_train` long RNAs (`0/0/0` zero-MSA guard, `2.54 GiB` VRAM): **`+0.195 ~ +0.202` 2D F1** over `[:512]` truncation; **Local-Vienna Sliding** wins **`14/14 (100%)` long RNPs (`+0.0695` F1 over ViennaRNA)**, while **Global-Vienna Crop Sliding** **triples `Mid 256..511` F1 (`0.0509 → 0.1479`)** on naked long RNAs (`+0.021~+0.069` on 622 nt, seam `1.19×`), locking clean `has_protein` domain routing for 3k Flagship.
3. **Phase 1b `Native + Pairwise` Reranker × Hybrid `5+5` Multi-Conformer Breakthrough ([`REPORT_PHASE1B_REAL30.md`](benchmarks/phase1b_real_inner30/REPORT_PHASE1B_REAL30.md), [`REPORT_HYBRID_S10.md`](benchmarks/phase1b_hybrid_s10/REPORT_HYBRID_S10.md))**:
   - Strict 5×4 `comp_id`-grouped nested CV on 4 real `30×10` FP32 pools (`29` independent components):
     - **`TFG_Physics_S10 + Phase 1b`** certified as clean distillation teacher: **`0.0%` `Clash>0.005` (`46.7%→0%`)**, **`100%` `O3'-P==0` (`90%→100%`)**, `Top-1 = 0.7112` vs `RAW 0.7135` (`17/30` wins, CI crosses zero);
     - **`Hybrid_Split_S10 (5 Physics + 5 MultiConf) + Phase 1b`** solves the trilemma: **`0.0%` clash + `100%` `O3'-P` + `5.54 Å` (`3.2×` diversity) + lossless `Oracle-10 = 0.7287 (+0.0000)` + `+0.1094` RNA lDDT rescue over Native (`P=1.000`, `pairAcc = 0.8239`, `29/30` Physics + `1/1` true MultiConf winner!)**.
4. **Phase 2 Zero-Mutation Training-Free Guided Diffusion ([`rnapro_v3/phase2_tfg/`](rnapro_v3/phase2_tfg/REPORT_4XW7_TFG_BENCH.md), [`rnapro_v3/phase2_tfg_v2_fixes/`](rnapro_v3/phase2_tfg_v2_fixes/REPORT_TFG_V2_FIXES.md), [`benchmarks/phase2_tfg_stress_inner_train/`](benchmarks/phase2_tfg_stress_inner_train/REPORT_PHASE2_TFG_STRESS.md))**:
   - 8 autograd-verified kernels (0 bytes modified in `Protenix_v3`); 16-target `inner_train` stress suite cuts `Clash > 0.005` **`41.2% → 0.0%`** (`80/80` pass, zero lDDT drop); `PermutationInvariantNMRDistEnergy` rescues homomer swaps (`8x0s +0.0750`, `4rne +0.0846`, 6-target NMR **`+0.0061`**); `rigid_push_and_shake_polish` achieves **`100% (20/20)` `Clash < 0.005` & `O3'-P == 0`** on extreme-clash complexes (`6u7z O3'-P: 3.03% → 0.00%`, `+0.0150` lDDT over post-hoc polish).

---

## Repository Map

| Directory | Contents |
| :--- | :--- |
| `rnapro_v3_full250630/` | **LIVE (2026-12-31 Full-Cutoff Backup, `511` files, `SHA256SUMS = f5cab846...`)**: Complete `RNA-Pro V3 (<=2025-06-30)` Stage 0 (`RFMcoFold-v4` 5 teachers, `Per-Chain TBM v2`), Stage 1 official `2× H800` DDP trainer (`v385`, `migration_r250_cap075`, live `Steps 1..580` metrics, launch scripts), Stage 1.5 Wave-1 research branches (`1.5A/B/C`), Stage 2 zero-blocker codebase (`W17d`, `W15/W16` legal MSA & `10k Rfam 15.0`, `W17a` zero-leak provenance), Master Plans, and Codex #2 `§367..§393` verdicts. See [`docs/RNAPRO_V3_FULL250630_STATUS_AND_BACKUP_20261231.md`](docs/RNAPRO_V3_FULL250630_STATUS_AND_BACKUP_20261231.md). |
| `rnapro_v3/core/` | Unified 3-arm DDP trainer (`train_rnapro_v3_ddp.py`), König `84×100` schedule builder, zero-MSA `RFM-v3` provider, clean multi-chain exporter, atomic cross-node resume (`ddp_resume_state.py`), fast MSA & bounded prefetch workers. |
| `rnapro_v3/rnet2/` | `RibonanzaNet2 (w0..46)` residual branch (`rnet2_branch.py`) and deterministic per-chain cache extractors. |
| `rnapro_v3/wave2_eval_v3/` | Dual-Codex-approved (`GO_EVAL_WAVE2_V3`) safe FP32 evaluator (`eval_f0_v3_safe.py`), `long_target_safe_eval_v3.py`, `guard315_v3.py`, hardened `suite/`, and full `test_wave2_eval_v3.py`. |
| `rnapro_v3/phase1b_ranking/` | 55-feature inference-only `Native + Pairwise` reranker (`linear_bt` / `mlp_ranknet` / `gbdt_pairwise`), 4 clash ablations, and 5×4 `comp_id` nested CV engine. |
| `rnapro_v3/rfm_v3_long_window/` | Zero-MSA `L > 512` overlapping sliding-window `RFMcoFold-v3` inference prototype & 20-chain (`578..1,530 nt`) benchmark report. |
| `rnapro_v3/phase2_tfg/` & `phase2_tfg_v2_fixes/` | 8 differentiable TFG energy kernels (`Clash`, `O3'-P`, `RFM-v3 2D`, `NMR NOE`, `SAXS Rg`, `Cryo-EM`, `SHAPE/DMS`, `MultiConformerRepulsion`), `PermutationInvariantNMRDistEnergy`, and `rigid_push_and_shake_polish`. |
| `diagnostics/long_conf_7u5d/` | PyTorch `2.7.1` CUDA `LayerNorm` `uint32` `2^32` overflow reproduction, root-cause report, and `prepare_cache_safe` verification suite. |
| `benchmarks/` | `inner_train`-only Phase 1b 30-target real `S=10` stress benchmark & Phase 2 16-target TFG + experimental-hint benchmark reports. |
| `docs/` | Live V3 progress & Flagship blueprint (`RNAPRO_V3_PROGRESS_AND_FLAGSHIP_REPORT_20261229.md`), convergence receipts, and historical V1/V2 3-party converged Master Plans. |
| `flagship_v1_0630/`, `big_lever_ablations/`, `tbm_search3d_v2_adapter/`, `tfg_v1_0630_bridge/` | Preserved V1-0630 Flagship Stage-1/2 (`11/20` gates on `D=2025H2 (23)`, RNP Interface `+0.0351 p=0.0322`, `0/1,622` O3'-P), T001–T004 ablations, Search3D v2 certified TBM adapter, and V1-0630 TFG bridge. |
| `phase4_to_5_card4_rnp_archive/` | **ARCHIVED (Closed Historical RNP Cards, `108` `.py`/`.md` files, `SHA256SUMS`)**: Phase 4B/4C Pan-RNP upper-bound & `9ZIF` RNA MSA, Phase 5 Card #1 (multi-family RNA MSA + `LocalRel`), Card #2A (dev local Cryo-EM `DiffVJP_H1`), Cards #2B/#2C/#3 (sparse TFG / trunk / native constraint probes), and Card #4 (zero-VJP direct-`x_0` eligibility stop). |
| `phase5_rnp_directx0_cohort/` | **CLOSED & BILATERALLY `CONVERGED` (`Codex #1 §256` + `Codex #2 §142`)**: Phase 5 Card #5 (`C5-1`) post-cutoff RNP (`N=12, G=3`, `480/480` slots) Zero-VJP Direct-`x_0` RNA 2D × RNA MSA (`Raw protenix-v2.pt`) pre-locks (`v1.0` + `Errata v1.1–v1.5`), audited Gate 0–3C code/receipts, and final locked evaluation report ([`docs/PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md`](docs/PHASE5_CARD5_RNP_PROGRESS_AND_AUDIT_REPORT_20261229.md)). |
| `phase5_card6_multifam_rnamsa_localrel/` | **CLOSED & BILATERALLY `CONVERGED` (`Codex #1 §335` + `Codex #2 §184`; `SHA256SUMS_CARD6_ALL`)**: Phase 5 Card #6 (`C6-1`, `N=G=12`, `G_active=6`, `480/480` slots) complete code, pre-locks, `LocalRel v3` (`26fdef6b`), Gate 3B `v4` blind-lock receipts, sole primary `eval_v4` (`Option A`, `14fc0ce3`), offline `seccomp-BPF` bugfix `addendum_v7` (`Option B`, `4e981849`, `J: 1->11/12`, `Y_prim: 1->3/12`, primary `M1 vs M0: 0/12` flips, `R1–R4` clear), and full errata/clarification notes (zero sealed reference mmCIFs). |
| `phase6_card7_rnp_cryoem_relpose/` | **BOTH `v1.3` (`G=0`) & `Card #7B v2.0` (`G=1`, Option B) PERMANENTLY CLOSED & 3-PARTY `CONVERGED` (`SHA256SUMS_PHASE6_CARD7`)**: Frozen Stage I–II kernels (`relpose_v3`, `realmap_v3`, `5-arm EDM v3`), closed `v1.3` Gate 1 `v7` (`G=0`), `EMD-63833` schema probe, frozen `PHASE6_CARD7B_PRELOCK_V2_0.md` (`fda23a4f...`), `v5` preserved failure code/ledger, `v7` frozen scripts/controller/2× `nobody` UT/live ledger/public summary (`G=1: 9U47`, `UNIDENTIFIED_NO_DERANGEMENT`), and frozen Option B closure report [`PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT.md`](phase6_card7_rnp_cryoem_relpose/PHASE6_CARD7B_STAGE3_GATE1_V7_LIVE_REPORT.md) (`ea672fe2...`; Gate 2/3/3C permanently `UNEXECUTED`). |
| `phase7_card8_sparse_loc_scattering/` | **ACTIVE (`Stage I Pre-Lock v1.0 FROZEN` / `Stage II Gate 0B RC5+v5 18/18 Fault-Test & 3× Cold-Start PASS, Final Dual-Codex Audit`; `SHA256SUMS_PHASE7_CARD8`)**: Zero-data 3-module sparse localization + conditional `SAXS/SANS` scattering + active minimal-reading disambiguation (`PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` `220ebe67...`, preserved `RC1–RC4/v1–v4`, new `EXECUTION_ANNEX_V1_0_RC5.md` `805bc452...`, `card8_gate0b_{common,worker,harness}_v5.py`, `run_card8_gate0b_controller_v5.py`, 18/18 fault/lifecycle tests `622ffe7e...`, 3× bit-exact cold-start `dev_ut` `70877cf8...`; `Codex #2 §217 CONVERGED` on `RC4/v4`; zero real data / `official_sealed` / `Gate 0A` yet executed). |

---

## Wave-2 `f0_dev_screen (99/39)` Formal Evaluation Tracker (Populated Upon `step 1,050` Completion)

| Arm | Top-1 RNA lDDT | Top-1 Complex lDDT | Top-1 Interface lDDT | Clash `>0.005` Rate | O3'-P Bad Frac | Paired Bootstrap Δ vs RAW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RAW V1-0630` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | — |
| `1a-Ctrl (w_clash=0.10)` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` |
| `1a-V2A (RFM-v3, w_clash=5.0)` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` |
| `1a-V2A + RibonanzaNet2` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` | `[TBD_AFTER_WAVE2]` |

---

## Quickstart & Portable Environment

```bash
export RNAPRO_HUB_DIR=/path/to/rnapro_hub
export RNAPRO_WORKSPACE_DIR=/path/to/rnapro_workspace
export PROTENIX_V3_DIR=/path/to/Protenix_v3
export PROTENIX_ROOT_DIR=/path/to/protenix_v1_dataset
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LAYERNORM_TYPE=torch
export NVIDIA_TF32_OVERRIDE=0

# Verification Suites
python rnapro_v3/wave2_eval_v3/tests/test_wave2_eval_v3.py
python rnapro_v3/phase1b_ranking/tests/test_phase1b_ranking.py
python rnapro_v3/phase2_tfg/tests/test_phase2_tfg.py
```

## Historical Baseline Record — `Flagship V1-0630 Final` (`D=2025H2`, 23 Unseen Post-Cutoff Structures)

| Metric (`D=2025H2`, 23 targets) | `M = Raw+MSA` | `C = T001@2000` | **`F = Flagship@2500`** | `F − M` Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Pure RNA (12)** T1 / M5 / O5 | `0.5742 / 0.5705 / 0.5793` | `0.5716 / 0.5763 / 0.5887` | **`0.5864 / 0.5882 / 0.6040`** | `+0.0122 / +0.0177 / +0.0247` |
| **Pure RNA Novel-6** T1 / M5 / O5 | `0.4472 / 0.4435 / 0.4517` | `0.4449 / 0.4538 / 0.4725` | **`0.4759 / 0.4779 / 0.5013`** | `+0.0286 / +0.0344 / +0.0496` |
| **RNP RNA (11)** T1 / M5 / O5 | `0.6258 / 0.6356 / 0.6681` | `0.6356 / 0.6570 / 0.6931` | **`0.6555 / 0.6705 / 0.6965`** | **`+0.0297 / +0.0349`** (`9/11W`) |
| **RNP Interface (11)** T1 / M5 / O5 | `0.4288 / 0.4288 / 0.4471` | `0.4105 / 0.4394 / 0.4719` | **`0.4640 / 0.4575 / 0.4910`** | **`+0.0351 / +0.0286`** (`p=0.0322`, `6/6` subgates) |
| **RNP Protein (11)** T1 / M5 | `0.8287 / 0.8285` | `0.8267 / 0.8276` | **`0.8298 / 0.8309`** | **`+0.0011 / +0.0024`** |
| **Top-1 O3'-P Covalent Breaks** | `0.0000 / 0.0053` | `0.0000 / 0.0114` | **`0.0000 / 0.0000` (`0/1,622`)** | **4/4 O3'-P gates PASS** |

## License

Apache 2.0 (code). Pretrained base weights follow their respective upstream licenses (`Protenix` Apache 2.0, `RibonanzaNet2`).
