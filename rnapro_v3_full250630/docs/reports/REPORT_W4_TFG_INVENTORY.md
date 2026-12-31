# `§31` 任务 B2：`v3_tfg_core.py` 兼容 `<=2025-06-30` 实验提示与多构象蒸馏清单（只读审计）

- **严格合规边界**：100% 只读审计；全部 `16` 条资产源经程序逐行校验 **`release_or_pub_date <= 2025-06-30`** 且**零包含**禁用源（`SHARC`、`Tb-seq`/`R09`、`MC-BlindTest`、`D_2025H2`、`E=2026`、`Sealed71`、`Lockbox`、`Rfam 15.1`、`post_2025_06_30_redacted`）。
- **共享引擎锚点**：`v3_tfg_core.py`（`SHA-256 = e8a69910bf6b583f...`，支持 Dead-Zone `mag_floor`、分模态独立 RMS 归一化、跨副本 `Ensemble-W2` VJP、Step-150 护栏 + 43 步 `Hpolish`）。

## 一、分级总览（直接供 H800 Stage 2 蒸馏准入决策）

| 分级 | 资产数 | 涵盖模态 | H800 Stage 2 准入裁决 |
|---|---:|---|---|
| **Tier 1（已实证王牌）** | `5` | `DANCE-MaP (GSE182552)`、`XSI/DEER Ensemble-W2`、`RMDB 191 (.rdat)`、`ArchiveII 609 (2A3+DMS)` | **准入蒸馏（须挂硬几何门 `clash=0 & O3'-P=0` + 独立第二试剂/重复门）** |
| **Tier 2（有条件 / 待筛或待补算子）** | `7` | `B04 icSHAPE (114.5k)`、`R06 滴定 (246)`、`S11 SAM-I (94)`、`X01 NMR NOE (3 RNA/RNP)`、`U4 SANS (2)`、`mcext (7 pre-2506)`、`X09 7NEJ` | **暂缓直接进 3D 蒸馏；先过结构窗口/2D切换/重原子NOE映射门，或作外部验证/防僵化哨兵** |
| **Blocked（本地缺关键原始数据）** | `2` | `EMDB 半图 (0 张独立半图, 278 张全图)`、`Ribonanza 214k (仅权重无CSV)` | **硬阻塞（严禁用 EMDB 全图自导自检；需先补半图 A/B 或原始 CSV）** |
| **Tier 3（已实证证伪 · 禁单独进 3D 蒸馏）** | `2` | 独立 `MOHCA-seq (6 RDAT)`、单介质零 NOE `NMR RDC (2K96/2KOC)` | **明确禁单独用于 3D TFG 伪坐标蒸馏（Round 2 V3/V4 已实证败于置乱 `J`）** |

## 二、全量 16 项 `<=2025-06-30` 实验资产明细（同步落盘 `tfg_pre250630_inventory.jsonl`）

| Asset ID | 模态 | 日期 (`<=25-06-30`) | 规模 | 本地就绪 | 实证分级 | 准入裁决 |
|---|---|---|---:|---|---|---|
| `TFG_CHEM_DANCE_MAP_ADD112_GSE182552` | `chemical_probing_multiconf` | `2022-04-21` | `1` | `READY_DIRECT` | `TIER1_PROVEN_ADMIT_WITH_GATES` | `ADMIT_CONDITIONAL_MULTICONF` |
| `TFG_ENSEMBLE_W2_XSI_KTA_PMC4755865` | `multiconf_distance_distribution` | `2016-02-23` | `1` | `READY_DIRECT` | `TIER1_PROVEN_ADMIT_WITH_GATES` | `ADMIT_MULTICONF_ENGINE` |
| `TFG_ENSEMBLE_W2_DEER_ADD_5E54_5SWE` | `multiconf_distance_distribution` | `2016-11-30` | `2` | `READY_DIRECT` | `TIER1_PROVEN_ADMIT_WITH_GATES` | `ADMIT_MULTICONF_ENGINE` |
| `TFG_CHEM_RMDB_191_RDAT_AND_DUAL_REAGENT_16PILOT` | `chemical_probing_1d` | `2024-10-14` | `191` | `READY_DIRECT` | `TIER1_PROVEN_ADMIT_WITH_GATES` | `ADMIT_WITH_SELECTION_AND_GEOM_GATES` |
| `TFG_CHEM_ARCHIVEII_609_DUAL_2A3_DMS` | `chemical_probing_1d` | `2024-02-24` | `609` | `READY_DIRECT` | `TIER1_PROVEN_ADMIT_WITH_GATES` | `ADMIT_HIGH_SCALE_1D_POOL` |
| `TFG_CHEM_PRISMNET_ICSHAPE_B04_GSE145805` | `chemical_probing_1d` | `2021-04-06` | `114532` | `NEEDS_OPERATOR_CHECK` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `HOLD_PENDING_STRUCTURED_WINDOW_FILTER` |
| `TFG_CHEM_RMDB_RIBOSWITCH_TITRATION_R06` | `chemical_probing_multiconf` | `2024-07-30` | `246` | `NEEDS_OPERATOR_CHECK` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `HOLD_SELECT_SWITCHING_LENGTHS_ONLY` |
| `TFG_CHEM_SAM1_SHAPE_S11_GSE266263` | `chemical_probing_multiconf` | `2024-06-01` | `94` | `NEEDS_OPERATOR_CHECK` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `DO_NOT_USE_TRUNCATED_APTAMERS_WITHOUT_2D_GATE` |
| `TFG_NMR_NOE_WPPDB_BMRB_X01_RNA_SUBSET` | `nmr` | `2017-08-02` | `3` | `NEEDS_OPERATOR_CHECK` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `ADMIT_AFTER_HEAVY_ATOM_NOE_PROJECTION_CHECK` |
| `TFG_SANS_RNP_SASBDB_860_SASDGV2_SASDGW2` | `saxs_sans` | `2015-03-04` | `2` | `NEEDS_OPERATOR_CHECK` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `EXTERNAL_RNP_VERIFIER_ONLY_MISSING_FULL_ASSEMBLY` |
| `TFG_MULTICONF_PDB_SWITCHES_MCEXT_PRE2506` | `multiconf_pdb_pairs` | `2024-12-18` | `7` | `READY_DIRECT` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `ANTI_RIGIDITY_SENTINEL_SMALL_N` |
| `TFG_CRYOEM_EMDB_HALFMAPS_AUDIT` | `cryo_em_density` | `2025-06-30` | `278` | `BLOCKED_MISSING_HALFMAPS` | `BLOCKED_DATA_GAP` | `BLOCKED_NO_HALFMAPS_DO_NOT_SELF_EVAL_ON_FULLMAP` |
| `TFG_CHEM_RIBONANZA_214K_RAW_AUDIT` | `chemical_probing_1d` | `2023-12-01` | `0` | `BLOCKED_MISSING_RAW_CSV` | `BLOCKED_DATA_GAP` | `BLOCKED_WEIGHTS_ONLY_LOCAL` |
| `TFG_MOHCA_SEQ_R07_AND_ROUND2_V3` | `mohca_seq` | `2015-05-01` | `6` | `READY_DIRECT_BUT_DO_NOT_DISTILL` | `TIER3_EMPIRICALLY_FALSIFIED_STANDALONE` | `REJECT_STANDALONE_3D_TFG_DISTILLATION` |
| `TFG_NMR_RDC_SINGLE_MEDIUM_NO_NOE_V4A` | `nmr` | `2009-09-29` | `2` | `READY_DIRECT_BUT_DO_NOT_DISTILL` | `TIER3_EMPIRICALLY_FALSIFIED_STANDALONE` | `REJECT_SINGLE_MEDIUM_STANDALONE_RDC` |
| `TFG_NMR_RNADNA_7NEJ_X09` | `nmr` | `2021-06-09` | `1` | `NEEDS_OPERATOR_CHECK` | `TIER2_CONDITIONAL_NEEDS_FILTERING` | `LOW_PRIORITY_SHORT_DUPLEX_UNLABELED_UPL` |

## 三、给 H800 Stage 2 蒸馏的 3 条关键实操护栏
1. **优先进 Stage 2 的“干净双源”**：主干序列多样性靠 **Task B1 的 3,000 家族 `Rfam 15.0` 强教师 + `SS_cons` + 物理零 MSA `RFM-v4` / `RNet2 s-only`**；实验提示多构象与 1D 探测优先接入 **Tier 1 的 `ArchiveII 609 (2A3引导/DMS验真)` + `RMDB 191` + `DANCE-MaP 差值竞争 2D` + `Ensemble-W2 (0.35, stride=1)`**。
2. **每一条 TFG 蒸馏样本必须过“两道硬闸”**：① 物理洁净门（`Hpolish` 后重原子 `<2.0 Å` 碰撞 `== 0` 且 `O3'-P` 断键 `== 0`）；② 独立观测增量门（独立生物重复/第二化学试剂/留出 `W2` 严格优于原生与置乱 `J`）。
3. **诚实数据缺口提醒**：本地 `cryoFM-emdb` 虽有 `278` 张重合 `<=2025-06-30` RNA/RNP 全图，但**独立半图 A/B = `0`**；`Ribonanza` 本地仅存权重无原始 CSV；`X01` NMR 含 `3` 条 `<=2025-06-30` RNA/RNP NOE 条目但需完成氢原子到重原子的松弛投影校验后再入池。
