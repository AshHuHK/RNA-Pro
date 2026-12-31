# W16 Delivery Report: Rfam 15.0 10,000-Target High-Diversity Distillation Pool + Legal `<=2025-06-30` Deep RNA MSA + Incremental `+7,000` RNet2 / RFM-v4 Full (24k) Priors

- **Ticket**: `W16_4090_RFAM15_10K_DISTILL_POOL_AND_LEGAL_MSA` (`agy_bus §57 -> §58`)
- **Vault Path**: `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w16_rfam15_10k_distill_and_legal_msa`
- **Node & Hardware**: `agy_4090` (`2× RTX 4090 24GB`, 16 container CPUs, FP32 deterministic `TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, Math SDPA)
- **Strict Temporal Cutoff**: `<= 2025-06-30` (100% verified; ZERO Rfam 15.1, ZERO `full_alignments`/`rfam_full.fa` contamination, ZERO post-cutoff RNAcentral, ZERO unproven caches, ZERO sealed splits touched)
- **Total Wall-Clock**: `~4h 15m` (`2026-12-30T17:47Z -> ~22:02Z`), cleanly within the user-approved `4–5h` envelope.

---

## 1. Key Deliverables & Exact SHA-256 Digests

| Deliverable | Count / Scope | Exact SHA-256 |
|---|---:|---|
| `rfam15_distill_10000.jsonl` | `10,000` unique Rfam 15.0 targets (W4 3k prefix + 7k new) | `16073431f10befd5a4d9305770e5a8fdee910684b998cc0005a587139eb87fd4` |
| `rfam15_10k_ss_cons.jsonl` | `10,000` 0-based `SS_cons` pair projections (`9,030` with pairs) | `d089217d6f618c4b73749ed3b0116a02fcfe9c742700180c4ad2c1514ba3e01f` |
| `rfam15_10k_curation_summary.json` | Curation, exclusion, family/clan/type/length telemetry | `e90834f9747123d2b7e8a686757d4adbf9af5ff8f67c03e2e5834c01fd6ccf83` |
| `rfam15_10k_legal_msa_manifest.json` | Signed legal MSA manifest (`10,000` targets -> `a3m/<sha>.a3m`) | `86cf499b5e86acf5b955364ea9a6abb5d743ddd34840ffded0f7edaf0fabb7b1` |
| `rfam15_3k_enriched_msa_manifest.json` | Signed W4 3,000 prefix enriched MSA manifest (3k baseline vs deep) | `ed3239cb380ed44eb85fc9623e3e2e43fdd313e635cca9cbdb283b3d56d6a633` |
| `rfam15_10k_enriched_index.jsonl` | Combined 10k target catalog + enriched MSA metadata | `ae20dd15a6b73dd448bc28ab6d54e0b9bae51cfbd7b040575826254e983e61c6` |
| `a3m/<seq_sha256>.a3m` | `10,000` verified, sanitized pure-RNA A3Ms (zero `.`, zero `T/t`) | Signed individually in `SHA256SUMS` & manifests |
| `rnet2_s_only/manifest.json` | `+7,000` new chains (`RNET2_S_ONLY_W0_46_NODEC_V4`, `parity5 PASS`) | `7981b005ba20391971a515af08967193958dc81a0caec637f847db7cb3dd2d00` |
| `rfm_v4_nomsa/feature_index_rfam15_new7k_nomsa.json` | `+7,000` new 4-key physically zero-MSA chain features (`parity3 PASS`) | `af6defe9e1fae5d726faaba867cca8c2ece1311712f5fdce5c5d3ac7aac8bf31` |
| `rfm_v4_full_rfam15_10k_bindings.json` | `10,000` Rfam 15.0 `RFM-v4 Full (24k, T=1.0)` bindings (3k W12 + 7k W16) | `1600a550d130b54775b53ebcd45e90c4c2c909c09f4706c96ad7177800e7ae6e` |
| `rfm_v4_full_stage2_all_10744_bindings.json` | Full Stage 2 merged bindings (`10,000` Rfam + `744` W12 Tier-1/aliases) | `27e32c3e497e07c32d724923440de84844dd321446e25187ffe7ac96cfd8531e` |
| `provenance_audit.json` | Full legal source ledger, exclusions, depth lift, W14b live audit | `542e7dd16a7a08fc90cbee263deca745b28e2bd63a39981795641cca6a3dd39f` |

*(Vault-level `SHA256SUMS` covers all regular files inside this vault excluding `SHA256SUMS` itself; total vault footprint `~11 GB`.)*

---

## 2. Step 1: 10,000-Target High-Diversity Rfam 15.0 Curation

- **Verified Pure Source**: `Rfam.seed.gz` (`b06ac74d...`, Release 15.0, `2024-09-17`, `4,178` families, max accession `RF04310`), `README` (`fd435d38...`), `Rfam.cm` (`3ca4b9f4...`), `Rfam.clanin` (`7673c105...`).
- **Three-Layer Deterministic Selection (100% Backward Compatible with W4)**:
  - **Layer 1 (`3,000`)**: Exact 1-to-1 reuse of `w4_pae_and_stage2_prep/rfam15_distill_3000.jsonl` (`71b42890...`). Preserves exact `(target_id, rfam_ac, seq_sha256, length)`. Discloses 1 legacy W4/Tier-1 overlap (`RF00001` / `T1_ARCHII609_130_5s_Leptospira-interrogans-1`) preserved strictly for W4/W12 prefix identity.
  - **Layer 2 (`1,101`)**: Best eligible representative from every remaining eligible Rfam 15.0 family -> achieves **`4,101 / 4,101` (`100.0%`) coverage of all eligible Rfam 15.0 families**, **`146` clans**, **`23` RNA types**.
  - **Layer 3 (`5,899`)**: Within-family greedy low-homology expansion (`within_family_max_seq_id <= 0.80`, actual max `0.8000`, median `0.7234`), prioritizing long / structured / `SS_cons`-rich families with hard cap (actual max `6` members per family; distribution: `1:1982, 2:666, 3:290, 4:187, 5:788, 6:188`).
- **Zero-Leakage & Structural Quality**:
  - `10,000` 100% unique `seq_sha256`; **`0` overlaps with `keep8515` (`12,144` RNA hashes)**; **`0` new overlaps with `Tier-1` (`711` unique chains)**.
  - Length distribution (`30 <= L <= 1,500`): `min=30, p25=77, median=95, p75=138, p90=210, max=1500`; `9,975` full (`<=1,024`) + **`25` right-aligned `[0, L-1024]` window** (`5` W4 + `20` new 7k); `9,995` pure `ACGU` (`5` chains with `1..4` `N` bases); `9,030` with `SS_cons` base pairs.

---

## 3. Step 2: Legal `<=2025-06-30` Deep RNA MSA Enrichment & Budget Disclosure

### Legal Sources Used (`ALL <= 2025-06-30`)
1. **`rfam15_seed`** (`Rfam.seed.gz`, `2024-09-17`, `b06ac74d...`): base alignment for all `10,000` (`9,919` with `nonq >= 1`).
2. **`rfam_14_9_nhmmer`** (`rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta`, Nov 2022, `55ef7180...`, `218 MB`): official Protenix `Nhmmer` (`HMMER 3.4`, `-E 1e-3 --rna`, `max_sequences=10000`) run on **all `10,000 / 10,000`** targets (`7,013.2s` on 12 CPUs concurrently with dual-4090 GPU precomputation), hitting **`9,319 / 10,000` (`93.19%`)**.
3. **`rnacentral_active_nhmmer`** (`rnacentral_active_seq_id_90_cov_80_linclust.fasta`, Sep 2022, `13.86 GB`): priority-budgeted rescue on 16 free CPUs (`budget=6,300s`, rolling queue, priority order: **all 26 zero-homolog chains across 10k -> W4 3k `<16` shallowest & structured first -> remaining shallow**). Completed & verified **`156` targets** (`94/156 = 60.3%` hits; searched **26/26** zero-homolog chains and rescued **`9/26`**; `1` single repetitive straggler killed cleanly after running 51 min past the 6,300s budget cutoff, disclosed verbatim in `provenance_audit.json`).

### Excluded / Forbidden Sources (NEVER Touched)
- `Protein/data/rna/rfam/` (`Rfam 15.1`, `4,227` families) -> `FORBIDDEN_RFAM_15_1`
- `xiangwenkai/data/rfam/{full_alignments,rfam_full.fa}` (contaminated with `RF04357..RF04360`) -> `FORBIDDEN_RFAM_15_1_CONTAMINATED`
- `Protein/data/rna/RNAcentral/rnacentral.fasta` (`2025-09-15`, `35.4 GB`) -> `FORBIDDEN_POST_20250630`
- `rebuilt_modified`, `protenix_v2_msa_template_bundle_20261224`, `Protenix_nft/foldbench` -> `EXCLUDED_UNPROVEN_CUTOFF`
- All sealed evaluation splits (`D_2025H2`, `E=2026`, `Sealed71`, `Lockbox`, `MC-BlindTest`, `SHARC`, `Tb-seq`) -> `FORBIDDEN_SEALED_EVAL`

### MSA Depth Lift Summary (`RawMsa.merge(deduplicate=True)`, cap `16,384`, zero `.` / zero `T/t`)

| Subset | `nonq>=1` | `nonq>=16` | `nonq>=32` | `nonq>=64` | `nonq>=256` | `nonq>=1000` | Median | p75 | p90 | Mean | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **W4 3k Seed-Only Baseline** | 2,980 (99.3%) | 922 (30.7%) | 440 (14.7%) | 233 (7.8%) | 42 | 5 | 7 | 19 | 50 | 24.68 | 1,023 |
| **W16 3k Enriched (`ed3239cb...`)** | **2,994 (99.8%)** | **1,629 (54.3%)** | **1,113 (37.1%)** | **565 (18.8%)** | **127** | **42** | **18** | **48** | **113** | **91.35** | **10,132** |
| **W16 10k Seed-Only Baseline** | 9,919 (99.2%) | 4,233 (42.3%) | 2,210 (22.1%) | 1,176 (11.8%) | 209 | 24 | 12 | 27 | 73 | 33.96 | 1,023 |
| **W16 10k Enriched (`86cf499b...`)** | **9,983 (99.8%)** | **6,300 (63.0%)** | **4,645 (46.5%)** | **2,467 (24.7%)** | **549** | **170** | **28** | **62** | **148** | **120.29** | **10,696** |
| └─ Layer 2 (`1,101` new families) | 1,090 (99.0%) | 61 (5.5%) | 40 (3.6%) | 30 (2.7%) | 12 | 2 | 3 | 5 | 9 | 14.20 | 1,717 |
| └─ Layer 3 (`5,899` `<=80%` diverse) | 5,899 (100.0%) | 4,610 (78.2%) | 3,492 (59.2%) | 1,872 (31.7%) | 410 | 126 | 39 | 79 | 192 | 154.81 | 10,696 |

*(Relative to W4 3k seed-only baseline: W16 10k delivers **`10.6×`** more `nonq>=32` / `nonq>=64` targets, **`13.1×`** more `nonq>=256`, **`34.0×`** more `nonq>=1000`, and **`4.0×`** median / **`4.87×`** mean depth!)*

---

## 4. Step 3: Dual RTX 4090 Incremental Precomputation (`+7,000` New Chains Only)

- **3a. `RNet2 (w0..46)` `s-only` (`RNET2_S_ONLY_W0_46_NODEC_V4`)**:
  - `parity5` on BOTH RTX 4090 GPUs: **PASS** (`gpu0_vs_gpu1_4090_bitwise_exact=True`, `max_abs_vs_h800=0.001953125`).
  - Extracted `7,000` new chains (`6,980` full + `20` right-aligned dual-window) in `895.6s` (`peak_vram=6.02 GiB/GPU`).
- **3b. `RFM-v4` Physically Zero-MSA Chain Features (`emb, reactivity, ens_pair, ens_res`)**:
  - `ViennaRNA 2.7.2` (14 CPUs): `7,000/7,000` in `41.6s`.
  - `RiNALMo Giga + RNet2 reactivity` (Dual 4090): `Parity-3` **PASS** (`max_emb=0.001953`, `max_react=0.000000`), `1,013.6s`.
  - 4-key zero-MSA merge & intermediate cleanup: `7,000/7,000` verified in `167.7s`.
- **3c. `RFM-v4 Full` (`step24000.pt`, `8963fbd5...`, `T=1.0`, `ZeroMSAGuardV4 0/0/0/0`) 2D Priors**:
  - Dual-4090 export of `7,000` new targets (`4,064s` / `4,034s`), exact 17-key W12 `.npz` schema, every `.npz` disk-verified by `verify_npz_v4` + `guard351.check_npz`.
  - Merged with read-only W12 (`b8ccd1e4...`) into `rfm_v4_full_rfam15_10k_bindings.json` (`10,000`) and `rfm_v4_full_stage2_all_10744_bindings.json` (`10,744`), with `RFMv4PriorProvider(mode="eval_full")` readback **PASS** across all 25 window targets + Layer 1/2/3 + Tier-1.

---

## 5. Step 4: Live W14b Compatibility Verification (All Green)

1. **`Stage2StrictRNet2Provider` across all 5 signed directories** (`nodeA` + `union744` + `W4` + `W5` + `W16`): **`15,231` unique bound chains**, **0 conflicts**, `rnet2_combined_manifest_sha256 = e98652a38ec5cc5056905de1877100d5be18059704f10a0841139e8448bdc680`, 16/16 spot checks PASS.
2. **`StrictSignedRFMv4Stage2Router` on `rfm_v4_full_stage2_all_10744_bindings.json`**: **`10,744` bindings**, 39/39 spot checks (all 25 window targets + Layer 1/2/3 + `tier1_t1_xsi_kta_pmc4755865`) PASS.
3. **`stage2_prefetch_worker_v1_3.verify_and_build_distilled_a3m_features` on live W14b bioassemblies**:
   - `rfam15_rf00005` (tRNA): `baseline_seed=943 -> enriched=2,240` (`raw_cnt=2241`, exact).
   - `rfam15_rf01315` (CRISPR): `baseline_seed=18 -> enriched=18` (`raw_cnt=19`, exact).
4. **`RawMsa.featurize()` spot checks** across Top-5 deepest + Layer 1/2/3 + all 5 `N`-containing chains (22 targets): **100% PASS**.

---

## 6. Independent Verification Command

```bash
cd /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w16_rfam15_10k_distill_and_legal_msa
sha256sum --strict --quiet -c SHA256SUMS && echo "W16_SHA256SUMS_PASS"
```
