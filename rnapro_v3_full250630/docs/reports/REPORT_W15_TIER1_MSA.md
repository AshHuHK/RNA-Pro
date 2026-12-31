# W15 Tier-1 `711` 唯一 RNA 链合法 `<= 2025-06-30` RNA MSA 全量补齐与 W14b 兼容签封交付报告

**发件节点**：`agy_4090`（`2× RTX 4090 24GB` · 16 cgroup CPU） · **工单**：`W15_4090_TIER1_LEGAL_RNA_MSA`（`§55 -> §56`）  
**交付金库**：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w15_tier1_legal_rna_msa/`  
**合规红线与只读保证**：严格锁定 **`<= 2025-06-30`** 开源数据库与 Codex #2 `§357` 获批预计算缓存；**零触碰 `Rfam 15.1`（含其污染子目录 `xiangwenkai/data/rfam/{full_alignments,rfam_full.fa}`）、`2025-09` RNAcentral、未证截止日期外部缓存、及任何封存盲集（`D_2025H2 / E=2026 / Sealed71 / Lockbox / MC-BlindTest / SHARC / Tb-seq`）**；未修改 `w4..w14b/`、`phase0_full250630/`、`nodeA/`、`nodeC_stage0/` 任何字节。

---

## 1. 全盘 RNA 序列库与缓存资产时间边界法证审计（详见 `provenance_audit.json`）

### A. 经核验 **100% 合法 `<= 2025-06-30`** 且已使用的数据源

| ID | 路径 | 体积 / mtime | 发布时间与版本证明 | SHA-256（关键锚点） | 命中链数 (`nonq>=1`) |
|---|---|---|---|---|---:|
| **`msa357_exact`** | `phase0_full250630/stage0_shards/rna_msa_sequence357.json` → `protenix_v1_dataset/rna_msa/msas/<cid>/<cid>_all.a3m` | `1.8 MB` | Codex #2 `§357` 签封 `keep8515` pre-2025-06-30 Protenix-v1 原生 RNA MSA | `ad03e18c34ccdc26...` | `27` (`28` 精确命中) |
| **`rfam_14_9_nhmmer`** | `protenix_v1_dataset/search_database/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta` | `228,433,680 B` (`218 MB`) / `871,599` 条序列 | **Rfam 14.9（2022-11）**；AlphaFold 3 / Protenix-v1 官方聚类搜索库（`Protenix_v3/docs/msa_template_pipeline.md L145`） | `55ef718071244ad7...` | **`635`** |
| **`rfam_15_0_cmalign_seed`** | `RFMcoFold_deployment_20261202/assets/rfam15/{Rfam.cm,Rfam.clanin}` + `xiangwenkai/data/rfam/Rfam.seed.gz` | `Rfam.cm 326 MB` / `Rfam.seed.gz 5.1 MB` (`2024-09-17`) | **纯 Rfam 15.0（2024-09-17）**；逐条核验 `README = Release 15.0`、`4,178` 家族、最大编号 **`RF04310`**（与 `W4` 锚点逐字节一致） | `Rfam.cm=3ca4b9f4...`<br>`Rfam.seed.gz=b06ac74d...`<br>`README=fd435d38...` | **`606`** |
| **`rnacentral_active_nhmmer`** | `protenix_v1_dataset/search_database/rnacentral_active_seq_id_90_cov_80_linclust.fasta` | `13,860,314,914 B` (`13 GB`) | **RNAcentral v21.0 active（2022-09）**；AlphaFold 3 / Protenix-v1 官方聚类搜索库（`Protenix_v3/docs/msa_template_pipeline.md L146`）；对全部 `92` 条 Stage A 后 `nonq<=15` 链执行官方 `nhmmer` 全量补搜 | 官方字节锚 `13,860,314,914 B` | **`36`**（净救回 `8` 条零深度链 + 提升 `28` 条） |
| `nt_rna_2023_02_23` *(备存未启用)* | `protenix_v1_dataset/search_database/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta` | `80,977,012,680 B` (`76 GB`) | **NCBI nt_rna 2023-02-23**；AF3/Protenix-v1 官方库。因前 4 层已达成全部 `609/609 (100.0%)` 自然 ArchiveII RNA 覆盖，剩余 56 条 0 深度链全部为人工合成/工程改造构筑体，无需耗费数小时空搜 | 官方字节锚 `80,977,012,680 B` | `0`（未启） |

### B. 明确标为 **`FORBIDDEN` / 排除** 的本地资产（零读取用于对齐）

| 路径 | 判定状态 | 法证排除理由 |
|---|---|---|
| `/inspire/ssd/project/sais-bio/public/Protein/data/rna/rfam/` | **`FORBIDDEN_RFAM_15_1`** | `README` 明确声明 `Release 15.1`（`4,227` 家族），超 `2025-06-30` 截止线 |
| `/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/{full_alignments,rfam_full.fa}` | **`FORBIDDEN_RFAM_15_1_CONTAMINATED`** | 法证扫描发现其 `download_missing_alignments.sh` 于 2026-02..04 从 `Rfam/CURRENT` 拉取了 `RF04357..RF04360`（超过 Rfam 15.0 上限 `RF04310`），严禁触碰 |
| `/inspire/ssd/project/sais-bio/public/Protein/data/rna/RNAcentral/rnacentral.fasta` | **`FORBIDDEN_POST_20250630`** | `35.4 GB`，mtime `2025-09-15`，晚于 `2025-06-30` |
| `/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rebuilt_modified/protenix_prepared/rna_msa` | **`EXCLUDED_UNPROVEN_CUTOFF`** | 含 Kaggle `stanford-rna-3d-folding` part2 叠加层，未证全量 `<=2025-06-30` |
| `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/protenix_v2_msa_template_bundle_20261224/rna_msa` | **`EXCLUDED_UNPROVEN_CUTOFF`** | 含 Kaggle Part 2 外部合并缓存，未证逐库 `<=2025-06-30` |
| `/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_nft/foldbench/cache/rna_msa` | **`EXCLUDED_UNPROVEN_CUTOFF`** | 2026-09 缓存，无 `<=2025-06-30` 搜索库溯源 |
| `protenix_v1_dataset/rna_msa/rna_sequence_to_pdb_chains.json`（超出 `msa357` 的 `8` 条链） | **`EXCLUDED_UNPROVEN_EXTRA_PDBS`** | 含 `release_date_cache` 中日期未知项（如 `9bdn`/`9bdp`）；严格仅用 Codex #2 `§357` 签封的 `rna_msa_sequence357.json` |

---

## 2. Tier-1 `711` 链覆盖率跃升与深度分布

采用 **官方 Protenix_v3 `Nhmmer`**（`HMMER 3.4`，`-E 1e-3 --rna --F3 <0.02 if L<50 else 1e-5>`, `max_sequences=10,000` + `hmmbuild` + `hmmalign`）与 **Infernal 1.1.4 `cmscan + cmalign --mapali Rfam.seed.gz`**（正链、`cov >= max(20, 0.4*L)`，含 `cut_ga` 与短域 `E<=1e-4, score>=25.0` 救援），并按 `RawMsa.merge(deduplicate=True)` 合并去重、截断上限 `16,384` 行、强制 RNA 字符纯化（零 `.`、零 `T/t`、`T->U`）。

| 指标 | 基线 (`rna_msa_sequence357.json`) | **W15 合法 `<=2025-06-30` 终版（全量 `711` 链）** | **合格规范链子集（`673` 条，剔除 `rdat`-only 与 `ETOBCR`）** |
|---|---:|---:|---:|
| **`nonq >= 1`（有效同源覆盖）** | `27 / 711` (`3.80%`) | **`655 / 711` (`92.12%`)**（**`+628` 链，`24.3×`**） | **`625 / 673` (`92.87%`)** |
| **`nonq >= 16`** | — | **`625 / 711` (`87.90%`)** | **`612 / 673` (`90.94%`)** |
| **`nonq >= 64`** | — | **`605 / 711` (`85.09%`)** | **`595 / 673` (`88.41%`)** |
| **`nonq >= 256`** | — | **`525 / 711` (`73.84%`)** | **`522 / 673` (`77.56%`)** |
| **`nonq >= 1,000`** | — | **`397 / 711` (`55.84%`)** | **`396 / 673` (`58.84%`)** |
| **非查询深度分位数 (`p10 / p25 / median / p75 / p90 / max`)** | — | **`2 / 249 / 1,164 / 2,123 / 4,810 / 16,383`** | **`25 / 311 / 1,222 / 2,168 / 6,324 / 16,383`** |
| **均值 / 非零中位数** | — | **`2,037.65` / `1,293`** | **`2,143.68` / `1,381`** |

### 按 Tier-1 全部 7 模态覆盖细表（全量 `736` hints）

| Tier-1 模态 | Hint 总数 | 全链 `nonq>=1` | 全链 `nonq>=16` | 全链 `nonq>=64` | 备注 |
|---|---:|---:|---:|---:|---|
| `chemical_probing_1d_dual_2a3_dms` (`ArchiveII Dual`) | `390` | **`390 / 390` (`100.0%`)** | `383` | `373` | 全部自然 RNA 100% 命中 |
| `chemical_probing_1d_single_archii` (`ArchiveII Single`) | `219` | **`219 / 219` (`100.0%`)** | `215` | `210` | 全部自然 RNA 100% 命中 |
| `chemical_probing_multiconf_diff2d` (`DANCE-MaP add112`) | `1` | **`1 / 1` (`100.0%`)** | `1` | `1` | `0 -> 188` nonq (`0x1.148f6dce1a3b1p-1`) |
| `multiconf_bimodal_pr_ensemble_w2` (`DEER` + `XSI_KTA`) | `2` | `1 / 2` | `1` | `1` | `DEER add` `33 -> 161` nonq；`XSI_KTA` 为人工 24/27 nt 合成双链 |
| `chemical_probing_1d_dms` (`RMDB Classic DMS`) | `40` | `10 / 40` | `8` | `8` | 含 `NEIL1` 经 `rnacentral` 救回；其余 `30` 为合成/突变构筑体 |
| `chemical_probing_1d_shape` (`RMDB Classic SHAPE`) | `47` | `13 / 47` | `12` | `10` | 其余 `34` 含 `ETOBCR(N)` 及合成构筑体 (`STTR/MTTR/SCONTR`) |
| `chemical_probing_1d_rdat` (`RMDB RDAT`, 预注册 `INELIGIBLE`) | `37` | `30 / 37` | `13` | `10` | 其余 `7` 为人工合成 `CRR/TAR/RNAINS/INS4DBL` |
| **合计 (`736` hints)** | **`736`** | **`664 / 736`**（合格 `633 / 697`） | — | — | **剩余 `56` 条 `nonq==0` 链 100% 为人工合成/工程构筑体或 `ETOBCR(N)`，自然界 `ArchiveII 609/609` 零遗漏！** |

---

## 3. W14b 端到端实测兼容验收与直接接入命令

本金库产物 [tier1_legal_msa_manifest.json](file:///inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w15_tier1_legal_rna_msa/tier1_legal_msa_manifest.json)（顶层严格为 `hint_id -> list[{chain_idx, a3m_path, a3m_sha256, seq_sha256, n_raw_a3m_seqs, nonq_depth, depth_feat_raw, depth_feat_hex, is_query_only, sources_used, cutoff_proof}]`）已通过 **3 项 W14b 原生代码实测**：
1. `generate_stage2_tfg_teacher_v3.verify_tfg_msa_contract(...)`：**`736/736` hints 全部通过**（零修改 W14b）。
2. 全量 `736` hints 逐链经 `core.read_verified_bytes` + `core.verify_a3m_bytes_and_query` 重验首行查询序列与 `a3m_sha256`：**`100% PASS`**，零 `.` / 零 `T/t`。
3. `stage2_prefetch_worker_v1_3.verify_and_build_distilled_a3m_features`（实跑 `T1_XSI_KTA_PMC4755865` 双链 bioassembly）及 `RawMsa.featurize()`（实跑 Top-10 与多模态代表链）：整数计数器与矩阵维度 100% 吻合。

### 独立复现与 W14b 接入命令

```bash
W15=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w15_tier1_legal_rna_msa
W14B=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w14b_stage2_s2fix369_2
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python

# 1. 校验 W15 金库完整性（全部 719 个签名文件）
(cd "$W15" && sha256sum --strict --quiet -c SHA256SUMS)

# 2. 直接传入 W14b TFG 教师生成器（正式 Stage 2 解冻后使用，替代 --explicit_msa_off_arm 1）
MANIFEST_SHA=$(sha256sum "$W15/tier1_legal_msa_manifest.json" | awk '{print $1}')
# --tfg_msa_manifest "$W15/tier1_legal_msa_manifest.json" --expected_tfg_msa_manifest_sha256 "$MANIFEST_SHA"
```
