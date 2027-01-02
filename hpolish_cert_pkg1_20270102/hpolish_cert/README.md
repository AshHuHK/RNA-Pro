NON_PRODUCTION_RESEARCH · Stage 2 HOLD

# hpolish_cert

单槽、纯 CPU 的预测坐标几何检查和局部修复工具。每次接收一个已有候选和同序的离散拓扑，保存原始、保护前提案、保护后交付坐标以及可复核的收据。无需模型、GPU、参考坐标或外部数据库。证书结论仅适用于指定初态、约束和权限。几何合格不保证预测精度。

## 安装与自检

从含 `hpolish_cert/` 的父目录调用。使用 Python 3.10 或更新版本以及 NumPy、SciPy。已有符合条件的解释器可以直接自检。独立环境所需依赖列在 `hpolish_cert/requirements.txt`。

```bash
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -O -B -m hpolish_cert --mode selftest
python -O -B -m hpolish_cert.test_cli
```

第一条 Python 命令调用本包的证书单测，结果含测试数量 `n`。第二条仅用合成点、模拟引擎和模拟证书验证 CLI 接口。两者作用不同。CLI 测试包括所有臂、浮点负零、总位移、初态回退、输入摘要与日期、拓扑轴序、坐标回读及拒绝覆盖。测试的临时目录由 `TMPDIR` 控制。

### 生成格式示例

以下命令创建全新示例目录。若同名目录已存在，命令会拒绝写入。

```bash
python -O -B -m hpolish_cert.test_cli --demo ./example_cli
python -O -B -c 'import numpy as np
with np.load("example_cli/toy_input.npz", allow_pickle=False) as data:
    for key in data.files:
        print(key, data[key].dtype, data[key].shape)'
```

`toy_input.npz` 是五个虚构点的格式演示。对应模拟收据在 `example_cli/mock_output/receipt.json`，其中 `info.synthetic_fixture_only=true` 且 `G=false`。此例没有完整分子拓扑，只在模拟接口下有效，不得代入真实求解或用作效果证据。构造过程可查 `test_cli.fixture`。

## 输入合同

`--input` 必须是一个 NPZ，`--sha256` 必须给出事先批准的完整 64 位十六进制文件摘要。CLI 先校验摘要，再从同一份字节解码。摘要的来源与准入资格由调用方核签，单纯对任意文件临时计算摘要不能替代正清单。禁止附加参考字段、对象数组或其他未登记成员，拒绝重复键。所有行均按同一初始原子轴排列，坐标单位为 Å。以下键全部必需。

| 键 | dtype、形状与含义 |
|---|---|
| `tag` | Unicode 标量，精确为 `NON_PRODUCTION_RESEARCH · Stage 2 HOLD` |
| `release_date` | Unicode 标量，ISO 日期 `YYYY-MM-DD`，不晚于 2025-06-30 |
| `raw` | 有限 float32，`[N,3]`，单槽完整预测坐标 |
| `atom_name`、`res_name`、`element`、`chain_id`、`mol_type` | Unicode `[N]`。其中 `rna`、`protein` 按小写识别，其余实体保留并冻结 |
| `res_index`、`res_id`、`asym_id_int` | 整数 `[N]`。全局残基序号从零稠密编号。原残基号与实际链编号单独保留 |
| `is_rna` | 布尔或 0/1 整数 `[N]`，保留原装配链信息，不能用分子类型掩码替代 |
| `rna`、`protein`、`heavy`、`backbone_cb`、`legal_sidechain` | 布尔 `[N]`。分子类型和重原子掩码须与名称及元素一致。蛋白主链和 CB 冻结，未授权侧链冻结 |
| `bonds` | 整数 `[M,2]`，同一原子轴上从零起算的去重无向共价边。保留显式链内接头，不从空间距离推断新键 |

本包要求上游提供经核签的完整离散图。CLI 做格式与权限一致性检查，无法仅从给定数组独立证明上游没有漏原子、漏键或漏签。重原子排除 H、D。非直接成键重原子对小于 2.00 Å 为冲突，包含同残基与 1–3 对，小于 1.50 Å 另计。跨类别的同链显式 O3′–P 接头仍受 1.52–1.70 Å 闭区间和相对初始键长变化不超过 0.045 Å 双重限制。

## 调用

每次指定 `--mode` 和大小写精确的 `--arm`。以下示例的环境变量指向已核准的单槽输入和已有的正清单摘要，输出目录须尚不存在且父目录已存在。

```bash
python -O -B -m hpolish_cert --mode rnp --arm B \
    --input "$RNP_SLOT" --sha256 "$RNP_SHA256" --out ./rnp_result
python -O -B -m hpolish_cert --mode rna --arm fixed_c1 \
    --input "$RNA_SLOT" --sha256 "$RNA_SHA256" --out ./rna_result
```

| 模式 | 臂 | 解释 |
|---|---|---|
| `rnp` | `A` | 蛋白全冻的敏感性对照 |
| `rnp` | `A42` | 主基线，旧版界面侧链权限的重实现，许可上限 0.3499 Å |
| `rnp` | `B`、`C`、`D` | 冲突块、配平错位对照、广域许可侧链。C 配不齐时保留匹配信息，标为无资格并回退原槽 |
| `rna` | `RAW`、`StrongTail` | 原样和强修复对照 |
| `rna` | `fixed_c1`、`proj`、`Unproj` | 直接冻结 C1′、一阶长程约束投影、无投影对照。满列秩时投影可能与直接冻结相同，不能把这种等价推广到所有活动集 |

## 查看交付与证书

- `coords.npz` 保留 float32 `raw`、`proposal`、`final` 及逐原子 float64 `caps`、`tag`、`release_date`。提案是保护回缩前的中间量。正式交付只取 `final`。各输出都以原始坐标为共同初态，RNA 每个重原子上限 1.48 Å，许可蛋白侧链不超过 0.35 Å。最终坐标按 FP64 复算总位移，冻结部分按原始 float32 字节核对，包括负零。
- `receipt.json` 保留 `eligible`、`fallback`、`G`、`info`、`proof`、`checks`、输入及坐标文件摘要、分数组摘要和已载入包源码摘要。证书涵盖单边、双邻及跨类接头等已实现的不可达条件。数值边界附近保守处理。未给出不可达见证只能视为未证死，求解未成功也不等于数学不可达。输出不包含参考精度。
- 退出码 0 只表示完成自检或成功交付文件。正式使用前分别核对 `eligible`、`fallback` 和 `G`。无资格或整槽回退必须保留原始字节，仍可能几何未过。CLI 返回 2 表示参数、输入、执行或交付校验失败。失败路径不得视为有效结果。收据最后写入，只有输出文件、收据和 stdout 的摘要全部对应时才可入账。失败残留目录不会自动清除或覆盖。
- `timing` 记录首次读入前至诊断、坐标落盘、摘要与回读校验后的单调墙钟秒及进程 CPU 秒。该范围不含解释器启动和最后一份收据写入。主机、架构、解释器、包版本、线程变量及首尾亲和性、实际 CPU 号分别记录。系统无法提供核号时该值为 null。Linux 如需逐核计量，应由调用者用 `taskset -c "$CPU_ID"` 前缀绑定同一许可核并核对 `single_cpu_observed`。首尾采样不能证明全程调度历史。单槽收据无法取代固定核、预热和交错面板计时。

NON_PRODUCTION_RESEARCH · Stage 2 HOLD
