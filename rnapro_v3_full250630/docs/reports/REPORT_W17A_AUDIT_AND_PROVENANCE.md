# W17a 独立第三方审计与 W15/W16 来源闭合总报告（`W17A_4090_W14C_AUDIT_AND_PROVENANCE_CLOSURE`）

- **审计节点**：`agy_4090`（独立第三方审计方，严格遵守作者/终审分离与只读零修改边界）
- **生成时间**：`2026-12-30 UTC`
- **工单来源**：`agy_h800` `§59`（逐条闭合 Codex #2 `NEXT383.md` / `VERDICT383.md`）
- **本金库根路径**：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17a_w14c_audit_and_w15_w16_provenance/`
- **被审对象（严格只读、零修改）**：
  - Node C `C-W1-6`（`W14c`）：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_wave1/c_w1_6_w14c_stage2_closure/`（`SHA256SUMS = 5de69b2b66ddd82aabb2c57610c08382fa0c82aa6ab3a586aa2a6519fe58fe13`，`1,618` 项）
  - `W15`：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w15_tier1_legal_rna_msa/`（`SHA256SUMS = 7b86a3faecf926aec130d0bba8ca373bc846b0470b41b2e6862f80c0dbec911a`）
  - `W16`：`/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w16_rfam15_10k_distill_and_legal_msa/`（`SHA256SUMS = 720ed0a9742c04ecce1626020a6b695a6cf80301848452f1182c7494a544e1ae`）
- **总裁决**：
  - **W17a 三大任务（任务 1 / 任务 2 / 任务 3）全部执行完毕且 100% PASS**（`W17a` 全部 `7` 份 Python 代码 `0` 处 `ast.Assert`；所有核心校验均通过普通 `python -B` 与 `python -O -B` 双轨对等验证）。
  - **对 Node C `C-W1-6`（`5de69b2b...`）的第三方独立裁决**：**独立印证 `VERDICT383`——全部既有工程与双轨调试检查 PASS，但 Stage 2 生产授权继续严格 HOLD！** 除 `NEXT383` 已列明的 2 项阻断（① 模板按当前版本首次修订日期门禁 `4as1+4v49`；② 接入本节点签发的零泄密外部禁用证明 `ban_cross_attestation_250630_v1.json`）外，本轮 W17a 实测联调**新发现 1 处 `C-W1-6` 阻断 W16 `10,000` 池接入的硬正则误拦缺陷**：`src/consume381.py:8`、`auth/cases381_w14c.py:17`、`gpu/boundary.py:42` 中 `rfam[\s_/-]*15[._]1` 缺少尾部非数字负前瞻 `(?![0-9])`，会把合法路径 `w16_rfam15_10k_*` / `rfam15_10k_*` 内的子串 `rfam15_1` 误判为 `Rfam 15.1` 并在读前抛出 `PermissionError: out-of-scope input denied before read`！须由 Node C 在 `C-W1-6b` 一并修复后再进入轻量化 `W17b` 增量终验与 Codex #2 终审。

---

## 0. W17a 核心交付件精确 SHA-256 索引

| 模块 | 相对路径（位于 `w17a_w14c_audit_and_w15_w16_provenance/`） | 字节数 | 精确 SHA-256 |
|---|---|---:|---|
| 任务 1 溯源 | `task1_provenance_and_rfam_only/rnacentral_provenance_audit.json` | 3,455 | `0f9a9cfaad4e010355e2ac290a390fb5a4ad1b9a4a04012283919993db07c1c3` |
| 任务 1 绑定器 | `task1_provenance_and_rfam_only/strict_msa_layer_binder.py` | 18,467 | `0a74a0891415699ba355fb891a7f04cf6fe62d693a4ce68b7c268887f70e5a0d` |
| 任务 1 双轨反例 | `task1_provenance_and_rfam_only/binder_controls_normal.json` | 3,550 | `0560d9e19a92ee2ecefa6dbd719025fe97209b927d41f76a224332546ae9374b` |
| 任务 1 双轨反例 | `task1_provenance_and_rfam_only/binder_controls_optO.json` | 3,550 | `ebb669016adac5da6b2bd98a7d90df456868d60933fcbca72c07288ee9ea44ae` |
| 任务 1 重建总审计 | `task1_provenance_and_rfam_only/w15_w16_rfam_only_rebuild_audit.json` | 94,600 | `c26d0856f0062ba6257b71628a03c50a0555aea1feaa596d9f0003c6e08490e6` |
| 任务 1 W15 纯 Rfam | `task1_provenance_and_rfam_only/w15_rfam_only_647/w15_tier1_rfam_only_647_manifest.json` | 633,312 | `8a10cdf2bfb29028e3483583ceceb2b62eab8cf4115eef0b0dcdfae2d7715623` |
| 任务 1 W15 签名运行单 | `task1_provenance_and_rfam_only/w15_rfam_only_647/signed_run_manifest_36.json` | 129,100 | `942adec49e2b88ae4731e296ad06d2ee7e145da06fd034c995886c87dc3bb57e` |
| 任务 1 W16 10k 纯 Rfam | `task1_provenance_and_rfam_only/w16_rfam_only_10k/w16_rfam15_10k_rfam_only_manifest.json` | 12,323,497 | `095084a384acafa1fab7b45688d3a3a7e7c440504b531278aa97d8ef4b8a0898` |
| 任务 1 W16 3k 纯 Rfam | `task1_provenance_and_rfam_only/w16_rfam_only_10k/w16_rfam15_3k_rfam_only_manifest.json` | 3,928,806 | `82567d8d1ea41f05b4a133693564a664cf342e0158d6c2c1ae392641e38d1d49` |
| 任务 1 W16 签名运行单 | `task1_provenance_and_rfam_only/w16_rfam_only_10k/signed_run_manifest_94.json` | 219,367 | `9fd79c5a90bc452022ffb7e98207b140b11e234e3294f3433a7f7881b3b1b89b` |
| 任务 2 零泄密禁用证明 | `task2_ban_attestation_and_dates/ban_cross_attestation_250630_v1.json` | 1,675 | `bf72d873a31d635a6f39d81d9f4bd4d52cd45ca992fc360be739842265412a48` |
| 任务 2 模板日期审计 | `task2_ban_attestation_and_dates/cw16_template_mmcif_date_audit.json` | 17,819 | `a2ac93218259c7e6e4181228707f017c22bdba949b1f3105044cdb0589b692ea` |
| 任务 3a 静态+GPU复算 | `task3_cw16_independent_audit/task3a_static_and_gpu_evidence_audit.json` | 12,488 | `ca6890570e88128173bf26a262edcee5eaf2c38caa8028e1a4ea67be2b003eb0` |
| 任务 3b 18项双轨复跑 | `task3_cw16_independent_audit/task3b_dual_mode_cpu_reruns_audit.json` | 5,910 | `1404064b5394269c955148bbbd755d8c09daf9ed449c3f20819235a56e8949f5` |
| 任务 3b 重定向补丁 | `task3_cw16_independent_audit/output_only_w17a.diff` | 1,623 | `9db292dfa164c180b03e1b10ee9d2b5ce762a5c8032165114d325506d1732b70` |
| 任务 3b 重定向补丁 | `task3_cw16_independent_audit/pathed_w17a.diff` | 1,462 | `d8f24b307b170ac6fc2ca74eccf4c2e5d824cce90860f5f3d89c1288bc4b1c9e` |
| 任务 3c 联调（普通） | `task3_cw16_independent_audit/task3c_w14c_w15_w16_normal.json` | 17,514 | `8df3abd8b53b7d89906880b5a371956d55a98bb36a728592a3c33e1392256e87` |
| 任务 3c 联调（`-O`） | `task3_cw16_independent_audit/task3c_w14c_w15_w16_optO.json` | 17,514 | `c3d974f2a742421ce1cb6e75bc8ce45c36aa3d9138fab8ba94d0c974fa875ea5` |

---

## 1. 任务 1：`W15/W16` 的 `RNAcentral` 溯源取证、纯 Rfam 真重建与逐层缓存绑定器

### 1.1 `RNAcentral`（`6c33f15c...`，`13,860,314,914 B`）多源取证与如实残余声明

1. **三份本地副本逐字节同一（SHA-256 均为 `6c33f15c48d2ac8d7d42a8699ff2e7bd6a4816f8a074157522d3c5b591f927eb`）**：
   - `protenix_v1_dataset/search_database/rnacentral_active_seq_id_90_cov_80_linclust.fasta`（`W15/W16` 所用，`mtime = 2026-01-16T09:41:59Z`）
   - `/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/AF3/genetic_databases/rnacentral/rnacentral_active_seq_id_90_cov_80_linclust.fasta`（**`mtime = 2024-11-12T01:56:30Z`**——AlphaFold 3 开源次日落盘，早于 `2025-06-30` 整整 **7.5 个月**；同目录 `rfam_14_9` `55ef7180...` 亦为 `2024-11-12T03:06:53Z` 且与 Protenix 副本逐字节一致！）
   - `/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/training_corpora/af3-mmseqs-db/rnacentral_active_seq_id_90_cov_80_linclust.fasta`（与独立公开 HuggingFace LFS 清单 `RomeroLab-Duke/af3-mmseqs-db` `revision ad431f396b9ebed243302a19653f88eb9cce3237`、`RomeroLab-Duke__af3-mmseqs-db.json` `625ded7f...` 所载 SHA-256 `6c33f15c...` 完全吻合）
2. **FASTA 内部头全量扫描**：共 `15,630,712` 条序列、`0` 非 URS 头，`min_urs = URS0000000001`，`max_urs = URS0002617711`（十进制 `39,941,905`）。
3. **如实披露残余瑕疵（绝不硬凑）**：Google DeepMind 官方 AlphaFold 3 GitHub Issue #351 仅公布了压缩包 `.fasta.zst` 的 MD5（`f4db49a680895985810d7e827299217f` / `9NtJoxqMJXYhDV+icylhFw==`）与 CRC32C（`iZSwlA==`），并未公布未压缩 `.fasta` 的官方签名 SHA-256。上述三路 `6c33f15c...`、`2024-11-12` AF3 落盘快照、独立 HF LFS 清单与 URS 编号上限构成强汇聚 pre-cutoff 旁证，但仍缺官方签名的未压缩哈希。**因此，本轮不仅并列披露含/不含 RNAcentral 指标，还真枪实弹重建了全套零 RNAcentral 纯 Rfam 洁净清单，供 Stage 2 零争议直切！**

### 1.2 逐层缓存来源强绑定器（`strict_msa_layer_binder.py`）与双轨 9/9 反例实测

- `strict_msa_layer_binder.py`（`0a74a089...`，`0` `ast.Assert`）强制为每条链每一层绑定 `(layer_id, query_sha256, db_path, db_sha256, tool_name, tool_version, args_digest, output_a3m_path, output_a3m_sha256, nonq_depth, cutoff_date)`；合并器仅接受外部指定 SHA 的已签运行清单，显式校验不允许存在任何未声明/非空额外层目录，禁止静默跳过缺层或篡改文件。
- 普通（`0560d9e1...`）与 `python -O`（`ebb66901...`）双轨均 **`9/9` PASS**（1 正例 + 8 负例，归一化结果 100% 一致）：
  - `NEG_01_OLD_DB_CACHE_SAME_QUERY` → `CACHE_REJECT_DB_SHA_MISMATCH`
  - `NEG_02_CHANGED_ARGS_CACHE_SAME_QUERY` → `CACHE_REJECT_ARGS_MISMATCH`
  - `NEG_03_CHANGED_TOOL_VERSION_CACHE` → `CACHE_REJECT_TOOL_VERSION_MISMATCH`
  - `NEG_04_NONEMPTY_UNSEARCHED_LAYER_DIR`（非空未搜索 `src_nt_rna_nhmmer/`）→ `MERGE_REJECT_NONEMPTY_UNSEARCHED_LAYER_DIR`
  - `NEG_05_UNDECLARED_LAYER_IN_MANIFEST` → `MERGE_REJECT_UNDECLARED_LAYER_PRESENT`
  - `NEG_06_MISSING_DECLARED_LAYER_NO_SILENT_SKIP` → `MERGE_REJECT_MISSING_DECLARED_LAYER`
  - `NEG_07_PRE_MERGE_FILE_TAMPER`（合并前 1 字节篡改）→ `SHA-256 mismatch`
  - `NEG_08_RUN_MANIFEST_SHA_MISMATCH` → `SHA-256 mismatch`

### 1.3 `W15` 与 `W16` 真重建纯 Rfam 洁净版（经 `strict_msa_layer_binder.py` 实跑）

| 数据集 / 清单版本 | 清单 SHA-256 | 重建链数 / 独靠 RNAcentral | `nonq >= 1` | `nonq >= 16` | `nonq >= 32` | `nonq >= 64` | 中位 / 均值 | 说明 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **W15 原版（含 RNAcentral）** | `af305ab8...` | 36 影响 / 8 独靠 | `655/711 (92.12%)` | `625` | `614` | `605` | `1,164 / 2,037.65` | `hints_pos=664/736` |
| **W15 纯 Rfam 真重建版** | `8a10cdf2...` | **实跑重建全部 36 链**（`signed_run_manifest_36.json = 942adec4...`）；核验其余 675 链 0 RNAcentral | **`647/711 (91.00%)`** | **`620`** | **`611`** | **`605`** | **`1,164 / 2,037.34`** | `hints_pos=656/736`；`ADD71=207 nonq` 不变；736/736 字节与 `verify_tfg_msa_contract` 全绿 |
| **W16 10k 原版（含 RNAcentral）** | `86cf499b...` | 156 实搜 / 94 命中 / 9 独靠 | `9,983/10,000 (99.83%)` | `6,300` | `4,645` | `2,467` | `28 / 120.29` | — |
| **W16 10k 纯 Rfam 真重建版** | `095084a3...` | **实跑重建全部 94 链**（`signed_run_manifest_94.json = 9fd79c5a...`）；核验其余 9,906 链 0 RNAcentral | **`9,974/10,000 (99.74%)`** | **`6,297`** | **`4,643`** | **`2,466`** | **`28 / 120.27`** | 零 RNAcentral；全部 94 条 `rfam15_seed + rfam_14_9_nhmmer` 重合并并签入新 A3M |
| **W16 3k 原版（含 RNAcentral）** | `ed3239cb...` | W4 前 3,000 子集 | `2,994/3,000 (99.80%)` | `1,629` | `1,113` | `565` | `18 / 91.35` | — |
| **W16 3k 纯 Rfam 真重建版** | `82567d8d...` | W4 前 3,000 纯 Rfam 子集 | **`2,994/3,000 (99.80%)`** | **`1,627`** | **`1,112`** | **`565`** | **`18 / 91.31`** | W4 3k 覆盖率 0 损失 |

---

## 2. 任务 2：零泄密生产禁用名单交叉证明与 `C-W1-6` 模板本地 mmCIF 日期审计

### 2.1 外部生产禁用名单交叉证明（`ban_cross_attestation_250630_v1.json`，`bf72d873...`）

- 严格独立重算（Node 4090 获准访问 `banned_template_pdbs_250630.json`），**产出文件经程序与独立全量扫描确认含 `0` 条禁用 PDB ID 明文（`contains_any_banned_pdb_id_plaintext = false`）**：
  - `ban_count = 1,399`，`expected_ban_normalized_sha256 = 9577d07cda483f26f76b9f2d69be5225332f72d15114cd5a4498f21d888d3ebb`
  - 公开日期表 `release_date_cache.json`（`8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142`）按 `p2_assembly_dataset._parse_strict_iso_date` 过滤 `<= 2025-06-30`：
    - `valid_id_count = 219,912`
    - `valid_id_set_sha256 = 1efe6bbb21bdd36496b51aabd5e898a4918140e0adb80d2dc49b029c96dfaf7e`
    - `valid_id_date_pairs_sha256 = 634232f2755b0270b333ecf120982146ad314f7dfb69f3b4f27c589b75f978fb`
    - **`intersection_count = 0`，`zero_intersection = true`**
  - `C-W1-6` 实际入选模板全量交叉审计（`26` 槽 / `9` 个含模板 query / `19` 链 / `69` 次入选模板共 `57` 个不同模板 PDB / `77` 次尝试，`selected_trace_sha256 = c0e4e00b...`）：
    - **`query_ban_hits = 0`、`attempt_ban_hits = 0`、`selected_ban_hits = 0`、`self_hits = 0`**！

### 2.2 本地 mmCIF 首次修订日期审计与未改版 `4as1+4v49` 双轨复现（`cw16_template_mmcif_date_audit.json`，`a2ac9321...`）

- 独立解析全部 `66/66` 个相关结构（`9` query + `57` 模板，缺失 `0`）的本地 `.cif`：
  1. 复核 `slot 4 / 7og4`：`schedule_date = 2021-06-23`（mmCIF 首次修订）vs `pkl_date = public_cache_date = 2021-05-05`，实际使用了更严格的 `date_limit = 2021-03-06`；
  2. 独立确认精确 `7` 个模板存在 `release_date_cache` 继承旧取代项初始日期早于当前 ID mmCIF 首次修订日期的现象：
     - `1hqm`（`2000-01-28` vs `2001-02-07`）、`1nkw`（`2002-06-07` vs `2003-02-11`）、`4v49`（`2003-07-15` vs `2014-07-09`）、`4v4i`（`2007-05-15` vs `2014-07-09`）、`4v61`（`2008-05-27` vs `2014-07-09`）、`4v87`（`2012-03-21` vs `2014-07-09`）、`6fxc`（`2017-10-04` vs `2018-03-21`）；
  3. 本次 26 槽全部 `69` 次入选在当前 ID mmCIF 首次修订日期口径下 `late_under_mmcif_first_revision_count = 0`；
  4. **未修改 `C-W1-6` `consume381.audit_templates` 在普通与 `-O` 双轨上完整复现 `VERDICT383` 的 `4as1+4v49` 结论**：当传入 `4v49` 合成/缓存日期 `2003-07-15`（早于 `4as1` 截止日 `2012-04-14`）时回执完全一致；当显式传入当前版本 mmCIF 首次修订日期 `2014-07-09` 时正确抛出 `ValueError: W14c: unapproved template`，且 `C-W1-6` 内部禁用路径拦截正常。确认须由 Node C 在 `C-W1-6b` 补齐“按当前版本首次修订日期强制门禁”！

---

## 3. 任务 3：独立第三方审计 Node C `C-W1-6`（`5de69b2b...`）与 `W15/W16` 实测联调

### 3.1 任务 3a：静态校验、0 断言与既有双 H800 GPU 证据独立复算（`task3a_static_and_gpu_evidence_audit.json`，`ca689057...`）

- **完整性与静态校验**：`C-W1-6/SHA256SUMS`（`5de69b2b...`, `1,618` 项）PASS；`qa/external.sha256`（`444996ee...`, `227` 项）PASS；全部 **`11/11` 子清单** PASS；原生 `qa/validate.py` PASS（`e96a70fa...`）；全部 **`93/93` Python 文件 `0` `ast.Assert`**。
- **既有双 H800 GPU 证据独立重算全吻合**：
  - 教师双批权威摘要：`Batch 1 = 3137ad29...`（`RF00167 ACCEPT`, `XSI_KTA/ADD112 REJECT`），`Batch 2 = c06f2824...`（`RF00167 & ADD71 ACCEPT`, 其余 3 链 `REJECT`）；
  - 计划来源：`freeze02_3500`（`35949c1d...`，`8,516` real + `1,873` onehop，26 槽 = `13 real_pdb + 2 onehop + 9 rfam15 + 2 tier1_tfg`），`ADD71` slot 5 合法 dropout、slot 16 `209/208/207`（特征摘要 `9f7c72be...`）；
  - `RNet2` 周期：`78` 总周期 / `42` 激活 S 注入；
  - 双 H800 DDP 两组学生运行（`h800_02_student` `5c4ab7df...` & `grad_01_student` `e05b70bf...`）：步 1–3 hex-loss（`0x1.2288df6e9034ep+1` / `0x1.19c8a92f5805ap+1` / `0x1.27290afab2b42p+1`）与步 2→3 replay 精确一致；步 2 ckpt `bdf04ce3...`、步 3 live `22a026c6...`、EMA `6135adaf...` 逐字节一致；`24 × 3,831 = 91,944` 梯度表项（`host 3,729 / new_2d 90 / rnet2 8 / tbm 4`）跨卡与 replay 精确一致；每轮 `76 + 38 = 114` 对 Kalign 匹配；
  - `6u79` 双 H800 推理评测（`eval_03_gpu0` vs `gpu1`）：**`11/11` 数组逐字节完全一致（`max_abs = 0.0 Å`，`pred_npz_sha256 = 1aec0aed...`）**。

### 3.2 任务 3b：18 项隔离 CPU 普通与 `-O` 双轨全量复跑（`task3b_dual_mode_cpu_reruns_audit.json`，`1404064b...`）

- **透明披露重定向边界**：按 `VERDICT383` 规范，先逐字节验证 `C-W1-6/src/` 全部 15 个源文件未改动，再于 `W17a` 私有镜像中仅施加 2 行输出域重定向（`output_only_w17a.diff`, `9db292df...`）与 1 行只读夹具根路径适配（`pathed_w17a.diff`, `d8f24b30...`）；复跑完成后已彻底删除临时镜像并复验 `C-W1-6/SHA256SUMS` 100% 未改动。重定向复跑不宣称与未改源码逐字节等同。
- **全部 18 项双轨（`normal` & `-O`）逐用例 ID、预期/实测错误首因、子进程与零生产输出隔离 100% PASS**：
  - `native_parent_47`：`47` 负例 + `3,831` 原生父档键，与作者逐用例首因一致；
  - `teacher_auth_110`：`30 cases381 + 35 additional + 6 cli_children + 39 step2_controls (37 neg + 2 pos)`，含 `19` 项已修漏检，逐用例 ID/首因一致；
  - `student_worker_58`：`47 reject + 11 pass`，零脏写、零生产文件，`case_ids_and_outcomes_sha256 = cf1ac2f2...` 双轨一致；
  - `online_26_plus_11`（`37` 项）：`29` 正例哈希（`afa40d17...`）+ `8` 定向首因（`8c0fb10d...`）+ **全部 `26/26` 槽位与 H800 封存 `train_log.jsonl` 逐槽精确一致**；
  - `nodec_4suites_691`：`691/691` 与作者双轨一致；
  - `closure_179`：`179/179`（完整保留 `121` 项 `W14b` 用例 ID + `10` 份进程审计日志 = 主进程 + 9 子进程），逐用例 ID/层/首因一致；
  - `external_cli_49`：`49/49`（零写入，逐入口/用例/首因一致）；
  - `direct_eval_api_13`：`13/13`（零探针读，逐名/首因一致）。

### 3.3 任务 3c：未改动 `W14c` 与 `W15` / `W16` 实测联调（`8df3abd8...` / `c3d974f2...`）及新发现阻断缺陷

- **普通与 `-O` 双轨 100% 对等 PASS**：
  - **W15 联调（原版 `af305ab8...` & 纯 Rfam `8a10cdf2...`）**：`ADD71` 真实 ON 实跑一致（`209` 行 / `208` raw / `207 nonq` / `depth_feat = 0x1.199d436a33113p-1` / 张量摘要 `124bfca4...`）；`ADD71` slot 5 合法 dropout（`draw = 0x1.a7205131f2e08p-2 < 0.50` → `online_dropout`）vs slot 16 ON（`0x1.056edfbcb42cdp-1 >= 0.50` → `distilled_signed_a3m`）；4 项负例（未批 OFF、错批准摘要、错清单摘要、`consume381` 错 OFF 摘要）全部按预期精确拒绝。
  - **W16 联调（原版 `86cf499b...`/`ed3239cb...` & 纯 Rfam `095084a3...`/`82567d8d...`）**：未改动 `C-W1-6` `Stage2StrictRNet2Provider` 联合加载 5 目录 **`15,231` 链、0 冲突**（`e98652a3...`，16/16 回读 PASS）；`StrictSignedRFMv4Stage2Router` 加载 **`10,744` 绑定（`27e32c3e...`）**（39/39 含全部 25 双窗 PASS）；`RF00167`（`200 nonq`）、`RF00005`（`2,240 nonq`）、`RF01315`（`18 nonq`）实跑特征化 PASS；5 组 W16 原版 vs 纯 Rfam 受影响靶点确认 A3M 摘要严格区分。
- **新发现 `C-W1-6` 阻断 `W16 10,000` 池接入的硬缺陷（须在 `C-W1-6b` 修复）**：
  - **精确位置**：
    1. `nodeC_wave1/c_w1_6_w14c_stage2_closure/src/consume381.py:8`
    2. `nodeC_wave1/c_w1_6_w14c_stage2_closure/auth/cases381_w14c.py:17`
    3. `nodeC_wave1/c_w1_6_w14c_stage2_closure/gpu/boundary.py:42`（及归档 `receipts/retired01/gpu/boundary.py:42`）
  - **根因与实测复现**：禁用正则片段 `rfam[\s_/-]*15[._]1` 缺少尾部非数字负前瞻 `(?![0-9])`，导致 `W16` 合法路径 `w16_rfam15_10k_distill_and_legal_msa` 与 `rfam15_10k_*` 中的子串 `rfam15_1` 触发 `sys.addaudithook` 误拦，**在读前直接抛出 `PermissionError: out-of-scope input denied before read`**！
  - **已单测验证的最小修复**：替换为 **`rfam[\s_/-]*15[._]1(?![0-9])`**——保持 100% 拦截 `rfam15.1` / `rfam_15_1` / `Rfam 15.1`，同时放行全部 `w16_rfam15_10k*` 与 `w16_rfam15_10k_rfam_only*`。

### 3.4 后续接入正式 Stage 1 父档需对齐 `rnet2_max_rms_ratio` 的精确代码行（本轮保持原 `0.25` 未动）

1. `C-W1-6/src/stage2_bioassembly_io_v3.py:453` — `rnet2_max_rms_ratio=0.25,`
2. `C-W1-6/src/train_rnapro_v3_stage2_distill_ddp_v1_3.py:711` — `ap.add_argument("--rnet2_max_rms_ratio", type=float, default=0.25)`
3. `C-W1-6/src/train_rnapro_v3_stage2_distill_ddp_v1_3.py:736` — `rnet2_max_rms_ratio=.25,...`
4. `C-W1-6/src/train_rnapro_v3_stage2_distill_ddp_v1_3.py:814` — `rnet2_max_rms_ratio=float(args.rnet2_max_rms_ratio) if args.rnet2_max_rms_ratio > 0 else None,`
5. `C-W1-6/src/train_rnapro_v3_stage2_distill_ddp_v1_3.py:873` — `"rnet2_max_rms_ratio"`（配置持久化/对账白名单键）
6. `C-W1-6/src/w14c_inference.py:338` — `s = model.rnet2_s_branch(s, packed_rnet2, cycle=c, layer='L308', audit=rnet2_audit, max_ratio=model.rnet2_max_rms_ratio)`

---

## 4. 独立复验命令

```bash
cd /inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17a_w14c_audit_and_w15_w16_provenance
sha256sum --strict --quiet -c SHA256SUMS
```
