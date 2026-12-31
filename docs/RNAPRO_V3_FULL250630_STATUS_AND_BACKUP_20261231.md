# RNA-Pro V3 (`<= 2025-06-30` Full-Cutoff) — Live Training Status, Engineering Closure & Code Backup (`2026-12-31`)

> **Snapshot Timestamp**: `2026-12-31 05:25 UTC`
> **Backup Tree**: [`rnapro_v3_full250630/`](../rnapro_v3_full250630/) (`511` audited source/script/config/report files + [`SHA256SUMS`](../rnapro_v3_full250630/SHA256SUMS), `SHA-256 = f5cab84656a8577f0f755aa149583832fcc6426edf0ee31dfad8b1a20df342d7`)
> **Compliance Gate**: **100% PASS** — `0` secrets/keys, `0 / 1,399` plaintext post-`2025-06-30` banned PDB IDs (verified against normalized ban digest `9577d07cda483f26f76b9f2d69be5225332f72d15114cd5a4498f21d888d3ebb`), `0` binary weights/caches, `0` `__pycache__`/`.pyc`, `100%` Python `py_compile`, `100%` JSON validity, and `100%` `bash -n` shell syntax pass.

---

## 1. Executive Summary

This backup archives the complete production codebase, orchestration scripts, cryptographic receipts, Stage 0–2 technical reports, and independent **Codex #2** audit verdicts for the **`RNA-Pro V3 (<= 2025-06-30 Full-Cutoff)`** 3D RNA/RNP flagship pipeline:

| Pipeline Stage | Status (`2026-12-31 05:25 UTC`) | Key Verified Metrics & Cryptographic Anchors | Backup Directory |
| :--- | :--- | :--- | :--- |
| **Stage 0: Full-Pool Data, `RFMcoFold-v4` & `TBM v2`** | **COMPLETE & SEALED** | Full `<= 2025-06-30` pool (`8,515` assemblies / `6,107` RNA chains, zero leakage-dedup deletion); 5 calibrated `RFMcoFold-v4` teachers (`fold0..3` OOF + `full 24k`); `Per-Chain RNA TBM v2` (`pool_k=20`); `RibonanzaNet2 s-only` residual branch (`0` NaN, DDP verified). | [`stage0_rfm_v4/`](../rnapro_v3_full250630/stage0_rfm_v4/) · [`shared_core/`](../rnapro_v3_full250630/shared_core/) |
| **Stage 1: Official `2× H800` Flagship DDP (`3,500` steps)** | **LIVE & HEALTHY (`Step 580 / 3,500`)** | `RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL` (`crop=512`, `RFM-v4 OOF` + `RNet2 s-only` + `Per-Chain TBM v2`). Resumed cleanly from verified `ckpt_step_0250` (`d7bfb246...`) under approved `RNet2` guardrail amendment (`warn=0.40`, `hard_stop=0.75`); **`150/150` overlap steps (`251..400`) + `3,498` slot receipts bit-exact** (Codex #2 `§387/§391/§393`); **`ckpt_step_0500` PASS (`b521916f...`)**; latest `step 580` (`loss=1.9521`, `clash=9e-6`, `gn_rn=0.0049`, `post400_max_ratio=0.2787`, **`0` warnings `>= 0.40`**, `0` RNet2 clips). | [`stage1_flagship_ddp/`](../rnapro_v3_full250630/stage1_flagship_ddp/) |
| **Stage 1.5: Research & Readiness Branches (`Node C Wave-1`)** | **COMPLETE & ARCHIVED** | `1.5A crop=640` memory & runtime probes, `1.5B A35 pool_k=20` TBM evaluation, `1.5C ConfidenceHead` 250-step dry-run + CPU replay bank, `V1-0630` internal non-blind baseline, and independent `W14b` audit receipt (all sealed on shared SSD before Node C power-down). | [`stage1_5_research_branches/`](../rnapro_v3_full250630/stage1_5_research_branches/) |
| **Stage 2: Legal MSA (`W15/W16`), Provenance (`W17a`) & Zero-Blocker Code (`W17d`)** | **CODE PASS — ZERO BLOCKERS (`Codex #2 §393`)** | **W15**: Tier-1 legal RNA MSA coverage `3.80% -> 92.12%` (`655/711`, `ArchiveII 609/609 = 100%`, median `nonq=1,164`). **W16**: Expanded `Rfam 15.0` distillation pool `3,000 -> 10,000` (`4,101/4,101 = 100%` eligible families, `9,983/10,000 nonq>=1`, `10,744` `RFM-v4 Full` priors). **W17a + Codex #2 `§387`**: Zero-leak ban cross-attestation (`0/1,399`, `219,912` valid IDs, `0` intersection) + DeepMind AF3 v3.0 `2024-11-05` `rnacentral_active.fasta.zst` GCS byte-exact provenance (`6c33f15c...`). **W17d (`W14c_S2FIX391_W17D`)**: Zero remaining code blockers (`1,937` tests `0` fail, `0` `ast.Assert`, 81-chain zero-TOCTOU cache-PKL template snapshot `dd5e836b...`, `[[384,384],[512,512]]` paired student entry + bidirectional cross-size resume lock). *Stage 2 production remains on HOLD pending approved dual-H800 `512/512` 3-step student & replay dry-run (`NEXT393.md`).* | [`stage2_distill_and_tfg/`](../rnapro_v3_full250630/stage2_distill_and_tfg/) |

---

## 2. Stage 1 Official Flagship Live Telemetry & Amendment Summary

- **Training Configuration**: `Protenix v1.0.0 (2025-06-30)` host + `RFMcoFold-v4` 4-fold OOF 2D priors + `RibonanzaNet2 s-only` residual branch + `Per-Chain RNA TBM v2 (pool_k=20)`, `crop=512`, `diffusion_batch_size=32`, deterministic FP32 math / BF16 autocast, `2× H800 80GB`, `3,500` total steps (`Segment 1: 1..2,500`, `Segment 2: 2,501..3,500 -> EMA@3500`).
- **Step 401 `RNet2 s-only` Guardrail Amendment (`migration_r250_cap075/`)**:
  - Original trainer (`train_rnapro_v3_full250630_ddp.py`) triggered a hard `FloatingPointError` at Step 401 when `rnet2_s_only_branch.py` hit `residual RMS ratio = 0.25547 > 0.25` (despite healthy loss `1.6498`, `0` NaN, and `0/400` gradient clips).
  - Under approved Option-1 migration (`train_rnapro_v3_full250630_ddp_v385.py`, `warn=0.40`, `hard_stop=0.75`), Segment 1 resumed cleanly from verified `ckpt_step_0250` (`d7bfb246...`) with zero modification to upstream frozen scripts or `rnet2_s_only_branch.py`.
  - Independent verification (`Codex #2 §387 / §391 / §393`) confirmed **`150/150` overlap steps (`251..400`) and all `3,498` slot receipts bit-exact** to the original run, smooth crossing of Step 401 (`loss=1.6498`, `gn_rn=0.0035`, `max_ratio=0.25839`), and verified **`ckpt_step_0500` (`SHA256SUMS = b521916f5b90bd9ab7443e201437d89f4b3405994880f2579f370848b23b2afd`)**.
  - Per-step metrics CSV (`Steps 1..580`) and live JSON summary are archived at:
    - [`stage1_flagship_ddp/live_training_snapshot/stage1_metrics_steps_1_to_latest.csv`](../rnapro_v3_full250630/stage1_flagship_ddp/live_training_snapshot/stage1_metrics_steps_1_to_latest.csv)
    - [`stage1_flagship_ddp/live_training_snapshot/stage1_live_summary.json`](../rnapro_v3_full250630/stage1_flagship_ddp/live_training_snapshot/stage1_live_summary.json)
    - Reproducible launcher: [`stage1_flagship_ddp/official_2gpu/launch_stage1_seg1_251_2500_cap075.sh`](../rnapro_v3_full250630/stage1_flagship_ddp/official_2gpu/launch_stage1_seg1_251_2500_cap075.sh)

---

## 3. Directory Map (`rnapro_v3_full250630/`)

| Subdirectory | Contents |
| :--- | :--- |
| `docs/plans/` | Master Plans (`MASTER_PLAN_RNAPRO_V3_FULL250630_DRAFT_v1..FINAL_v3.md`, `RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md`, `PLAN_AND_PROTOCOL.md`). |
| `docs/reports/` | Complete milestone reports from Node C (`STAGE0_REPORT.md`, `NODE_C_WAVE1_REPORT.md`, `NODE_C_W14C_REPORT.md`) and Node 4090 (`REPORT_W4..W17D`). |
| `docs/codex2_verdicts/` | Independent Codex #2 audit verdicts & next-step gates (`VERDICT367.md` through `VERDICT393.md`, `NEXT381..NEXT393.md`). |
| `shared_core/` | Atomic cross-node resume (`ddp_resume_state.py`), `rnet2_s_only_branch.py` & DDP unit check, unified Node A/shared core utilities, and multi-node bus orchestrator (`channel_sync.py`, `NODE_C_WAVE1_BRIEF.md`, `SCHEDULE_POLICY_10H.md`). |
| `stage0_rfm_v4/` | Full-cutoff (`<=2025-06-30`) pool audit scripts, `RFMcoFold-v4` training/calibration/OOF export scripts, all 5 teacher run contracts/summaries (`fold0..3` + `full`), and `Per-Chain RNA TBM v2` engine. |
| `stage1_flagship_ddp/` | Official `2× H800` DDP trainers (`train_rnapro_v3_full250630_ddp.py` & `v385`), `migration_r250_cap075/` guard/parity/amendment kit, reproducible launch script, verified `ckpt_step_0250`/`0500` checksums, live per-step training metrics (`Steps 1..580`), and archived `4× H800` (`stage1_4gpu_v371`) scripts. |
| `stage1_5_research_branches/` | Node C Wave-1 deliverables (`1.5A crop=640`, `1.5B TBM A35 pool_k=20`, `1.5C ConfidenceHead`, `V1-0630` internal baseline, `W14b` audit receipt, `verify_wave1.sh`, `WAVE1_CLOSURE_SHA256SUMS`). |
| `stage2_distill_and_tfg/` | Zero-blocker Stage 2 closure codebase (`w17d_w14c_final/` — `W14c_S2FIX391_W17D`), Node C `cw16` base, `W15` Tier-1 legal RNA MSA pipeline, `W16` 10,000-entry `Rfam 15.0` distillation & legal MSA scripts, `W17a` zero-leak ban cross-attestation & strict MSA layer binder, plus `W4..W12` prep scripts. |

---

## 4. Cryptographic Provenance & Checksums

| Artifact | SHA-256 Digest |
| :--- | :--- |
| `rnapro_v3_full250630/SHA256SUMS` (`511` files) | `f5cab84656a8577f0f755aa149583832fcc6426edf0ee31dfad8b1a20df342d7` |
| Production template ban normalized set (`1,399` IDs, excluded from repo) | `9577d07cda483f26f76b9f2d69be5225332f72d15114cd5a4498f21d888d3ebb` |
| `Stage 1` `ckpt_step_0250/SHA256SUMS` | `d7bfb24661738ef03b5fc62681aeed8ee7f7722805880dcff43a4d0d61a27b51` |
| `Stage 1` `ckpt_step_0500/SHA256SUMS` | `b521916f5b90bd9ab7443e201437d89f4b3405994880f2579f370848b23b2afd` |
| `Stage 1` `argv_seg1_251_2500_cap075.json` | `5afe0e31f1f02f3c811d2fee074345cdfd47b53491c4038308aa56ac89df71b0` |
| `W17a` `ban_cross_attestation_250630_v1.json` | `bf72d8732a460785...` (see `w17a_provenance_and_attestation/SHA256SUMS`) |
| `W17d` `W14c_S2FIX391_W17D` `SHA256SUMS` (`270/270` PASS) | `c6c3b1c9...` (see `w17d_w14c_final/SHA256SUMS`) |
| DeepMind AF3 v3.0 `2024-11-05` `rnacentral_active.fasta` (uncompressed) | `6c33f15c...` (verified byte-exact by Codex #2 `§387`) |

> *Note on excluded artifacts*: Model weights (`.pt`/`.ckpt`), raw tensors/caches (`.npz`/`.pkl`), raw sequence/MSA databases (`.a3m`/`.fasta`/`.cif`), full-verbosity `slot_receipts.jsonl`/`train_log.jsonl` logs, and `banned_template_pdbs_250630.json` are intentionally excluded from Git and retained on encrypted/shared SSD storage.
