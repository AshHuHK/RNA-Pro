# Panel-Confirm · v2 L0 · §51

## 冻结名单与推断边界

从委派的八条候选中严格保留四条。唯一盲推输入 [confirm_inputs.tsv](confirm_inputs.tsv) 的 SHA256 为 84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc。聚合物保持原生标准 ACGU。每靶按装配 1、模型 1，其中前三个为多构象 NMR，仅指定模型 1 作评测，不选最接近预测的模型。

| ID | CCD | 暂定分组 | 首发日 | 观测 C1′ / 全长 | 模型数 |
|---|---|---|---|---|---|
| 7FHI | 53D | 氟喹诺酮结合单凸起 RNA | 2021-12-01 | 20/20 | 11 |
| 8ZNQ | NAZ | ACG/AUA 基序 | 2025-06-04 | 30/30 | 10 |
| 7RWR | FMN | 黄素氧化还原适配体 | 2022-07-20 | 38/38 | 10 |
| 8T5O | TAC | 四环素 RNA device 43 | 2025-02-19 | 111/124 | 1 |

- 8T5O 缺失 1–4、113–114 和 118–124。请按 label_seq_id 对齐，不得压缩。TAC 的 32 个重原子全观测，存在 Mg 配位，L0 臂仍无离子。四靶与 W0、指定训练 681、开发 31、彼此间均无相同的 20-mer。8T5O 对更宽历史 Pre 面板有 5 条共享 20-mer 记录。见 [审查表](curation/audit.tsv)、[家族依据](curation/families.tsv)、[CCD 审计](ccd_check/README.md)。分组基于本地构造与功能描述，无已认证的新折叠或进化独立主张。预期候选数受清洁约束限制。即使四组均有改善，四个家族的配对双侧精确符号翻转检验也无法达到 0.05。
- 7KVU、7WII 的 RNA 内第一个单体为 GTP，7WII 的 NPR 还含 C17 占有率 0 与 O18 占有率 0.4。8ZAU 的第 63 位为 1MA。9IWF 的 XAN 确为自由配体，C 链 GTP 的 O3′ 与 A 链首位 P 经共价键连接。本地标签指出 9IWF 是 xanthine-II、8Q6N 是 xanthine NMT-46。仅按共同黄嘌呤识别大类保守分组，独立存在的共价端基已足以排除 9IWF。本次没有进行截短、投影、替代或更换候选。
- curation/ 及 ccd_check/ 独立锁定。前者核验本地首发元数据、ordinal=1、文件 SHA 和装配、共价关系、重原子、片段重叠。后者用 CPU v2 实际特征及 CCD 图检查。freeze.py 交叉验证并生成唯一网络输入，以及供预测端精修使用的无构象图 graphs.json。metadata.json 按指定公开条目复查标题、分组和 NMR 元数据，不向推理进程提供。只按首次发布日期分层，不能保证 mmCIF 在发布日期后绝无修订。

## 交给 B 的接口

程序沿用 W0 中受 SHA 约束的 v2 主机、原生采样、置信头和共同带生成。三个独立新种子为 20270111、20270112、20270113。所有 3D 输入均仅由盲表中的序列和给定 CCD 确定，标识符只供分组。实际特征内容及字节顺序与完整带的摘要见 matrix.tsv。采样前先在 7FHI 20270111 做零力全程及实际窗口门检，要求 200 个输入和原生终点完全一致。FP32、Math SDPA、禁 TF32、10 循环、200 步、B=1，不使用 MSA、模板和预训练序列表征。不同底座可按同样方式重建完整随机带并逐字节比对。

- results/<ID>/<seed>/L0/ 与 W0 同格式，含 tape.npz、原始坐标、置信度、各步输入哈希、输入和特征摘要。独立排名按各臂原生 ranking_score 降序，同分取更小种子，应用到所有终态。
- poses/v2/<ID>/<seed>/NoForce/{raw,fixed_budget,with_rollback}.npz 与 W1 同格式。polish.json 记录三态哈希、回退、跳过及固定预算几何量。HpolishV3 与 W1 的 SHA256 必须同为 d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6。blind_chem.py 仅把无坐标图文件路径指向本面板。PB 参数和回退条件不变。decisions.tsv 仅为预测端安全决定。未使用新面板参考坐标打分。B 请按预注册用冻结评测器、参考解析用 curation/audit.tsv 的 RNA、lig_asym、ordinal1、assembly、missC1、pdb_sha256 和本目录 graphs.json。
- 复核时先在本目录执行 sha256sum --quiet -c SHA256SUMS。panel、engine、polish、verifier、upstream、poses 六份 .sha256 清单可在本目录单独复核。盲精修只读重放命令为 bash cpu.sh repeat_blind.py all。所有写入式重算必须另用对应深度的新目录，保留此前封存清单。在新目录中 GPU 0 仅经频道 work/a02_preflight/gpu0.sh 启动，先核验 hostname && nvidia-smi、GPU 0 低于 500 MiB、无计算 PID 和 Stage 1 DDP。运行 run_confirm.py gpuconf1，保留 gpuconf1.log，再运行 bash finish_cpu.sh gpuconf1。

## 本地预测端核对

7FHI 第一颗的全程 200 步及窗口 66 步 VJP 均与原生逐位相同，200/200 步输入全等，终点最大差 0.0 Å。冻结 4,174 个状态张量无变化。prefix.py 在 GPU 进程外用同样种子分别生成完整的 ref_pos、ref_mask、ref_element、ref_charge、ref_space_uid、ref_atom_name_chars 和 atom_to_token_idx。compare_prefix.py 验证以上 84/84 个字段与实际进入模型的哈希一致。ccd_check 中的 w0_order_features_sha256 仅用于配体建模局部摘要，与 matrix.tsv 中全张量摘要的定义不同。

12 条精修另进程逐位重复，1 条原生安全直接跳过，11 条接受修改，0 条回退。原生首选种子为 7FHI 20270112、8ZNQ 20270113、7RWR 20270111、8T5O 20270113。预测端结果如下，详见 safety_summary.log 和 decisions.tsv。

| 组别 | <1.5 Å 对数 | <2 Å 对数 | PB 通过 | 预测端全安全 |
|---|---|---|---|---|
| 全部原生 | 25 | 105 | 2/12 | 1/12 |
| 全部精修 | 0 | 0 | 12/12 | 12/12 |
| 首选原生 | 8 | 31 | 1/4 | 0/4 |
| 首选精修 | 0 | 0 | 4/4 | 4/4 |

全安全只表示同一预测端硬门通过。原始和精修各 12 条均无窄窗越界、核糖翻转、残基内键错误或配体 CCD 手性 / E/Z 错误。尚不能据此判断配体是否结合到正确位置、Probe 是否改善或 D4 是否通过独立有效性门。未在预测侧用参考坐标打分。
