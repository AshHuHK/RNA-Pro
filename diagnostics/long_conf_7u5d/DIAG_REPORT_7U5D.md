# `7u5d` / `7u5e`（`L = 4104`）置信度 `NaN` 故障根因诊断与 `eval_f0_v3.py` 预防性审计报告

- **任务归属**：Task A（`§19` 最高优先级）· 执行节点：`agy_4090`（`2× RTX 4090 24GB` + `834 GiB RAM`）
- **环境**：Python `3.12.9` · PyTorch `2.7.1+cu126` · CUDA `12.6` · cuDNN `90501` · FP32（`TF32=False`, Math SDPA, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LAYERNORM_TYPE=torch`, `torch.use_deterministic_algorithms(True)`）
- **只读边界遵守**：零修改 `nodeC/`、`shared_code/`、`nodeA/`、`Protenix_v3/` 与冻结权重；全部补丁与单测均落盘于 `$HUB/node4090/diag_long_conf_7u5d/`。

---

## 一、核心结论（100% 实证锁定精确根因）

Node C 上 `7u5d` 与 `7u5e`（`L=4104, N_atom=36,286`, `MIXED`）在跑完 10 轮 trunk 与 10/10 diffusion 后于 `export_raw_s10_bank.py:736` 报错 `RuntimeError('Mandatory native ranking_score missing or non-finite on sample 0!')`，**精确底层根因是 PyTorch `2.7.1+cu126` 的 CUDA `vectorized_layer_norm_kernel` 32 位索引回绕 Bug（阈值精确为 `numel > 2^32`，即 `L > 4096`）**：

1. **触发位置**：`Protenix_v3/protenix/model/modules/diffusion.py:86-94`（`DiffusionConditioning.prepare_cache`）：
   ```python
   pair_z = torch.cat([z_trunk, self.relpe(relp_feature)], dim=-1)  # [4104, 4104, 256]
   pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
   ```
   当 `L = 4104` 时，`pair_z` 总元素数为 **`4104 × 4104 × 256 = 4,311,760,896 = 2^32 + 16,793,600`**（刚好比 `2^32 = 4,294,967,296` 超出 **`16,793,600`** 个元素，即 **`L = 4096` 是最大安全长度，而 `7u5d`/`7u5e` 恰是 `f0_dev_screen (99)` 中仅有的 2 条 `L > 4096` 靶点**，第 3 长靶点 `8ves` 仅 `L = 1760`）。
2. **精确核函数与回绕证据**（`torch.profiler` + `aten.native_layer_norm` 实测）：
   - `torch.float32`、`torch.bfloat16`、`torch.float16` 在 `N = 256` 下**调度完全相同的模板核**：
     ```cpp
     void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<float, float>(
         int N, float eps, float const* X, float const* gamma, float const* beta,
         float* mean, float* rstd, float* Y)
     ```
   - 核内首参 `N` 为 32 位 `int`，行基址 `blockIdx.x * N` 按 32 位无符号整型（`uint32_t`）计算。当行号达到 **`2^24 = 16,777,216`**（`16,777,216 × 256 = 2^32 ≡ 0 mod 2^32`）时，地址回绕至第 `0` 行：
     - 实测 `mean[16,777,216] == mean[0] == -0.04907`、`rstd[16,777,216] == rstd[0] == 1.024`（精确回绕复现）；
     - 尾部 **`65,600` 行 × `256` = 精确 `16,793,600` 个元素**（token 行 `4088..4103`）完全未被核函数写入；
     - 由于 `export_raw_s10_bank.py` 开启了 `torch.use_deterministic_algorithms(True)`（PyTorch 自动设置 `fill_uninitialized_memory = True`，将 `torch.empty` 输出预填为 `NaN`），尾部 **`16,793,600 / 16,793,600` 个元素全部保留为 `NaN`**！
   - 反证对照：当 `N = 255`（不可向量化，退回 `int64_t` 索引的标量核）或 `M × N == 2^32`（`L = 4096`）时，`bad = 0`；当 `M × N = 2^32 + 256`（多 1 行）时，`bad = 256`（精确 1 行 `NaN`）；更换为 `N = 512`（`M = 2^23 + 1024`）或 `N = 1024`（`M = 2^22 + 1024`）时，均在精确 `row * N == 2^32` 处爆发 `NaN`！
3. **完整事故因果链（解释了全部时间线与报错）**：
   - **Trunk 10 cycles（`13:05–15:17Z`，13m13s/cycle）**：`z` 形状 `[4104, 4104, 128]`（`numel = 2.156B < 2^32`），全部有限且正常收敛。
   - **Trunk 结束 → `prepare_cache`（`15:17Z`）**：`layernorm_z([4104,4104,256])` 在 `80GB H800` 上未 OOM（`48.2 GiB` 装得下），但静默产生 `16,793,600` 个 `NaN` 污染 `pair_z` 尾行 `4088..4103`！
   - **10 次扩散抽样（`15:17–16:00Z`，4m18s/draw）**：`pair_z` 的 `NaN` 经 `AttentionPairBias` 瞬间扩散至全部 4,104 tokens，`xyz_b` 全为 `NaN`；因 `export_raw_s10_bank.py` 在 `prepare_cache` 与每步 diffusion 后均无 `isfinite` 检查，白跑 45 分钟全 `NaN` 扩散。
   - **ConfidenceHead（`16:00:51–16:01:56Z`，`65s`）**：接收全 `NaN` `xyz_b` → `cdist(NaN, NaN) = NaN` → `pae_logits = NaN` → `ptm/iptm/ranking_score = NaN` → `_extract_primary_scores` 抛出 `RuntimeError('Mandatory native ranking_score missing or non-finite on sample 0!')`！

---

## 二、已排除假设与逐项验证矩阵

| 探针编号 | 测试对象与条件 | 结果 | 结论 |
|---|---|---|---|
| **P1** | `7u5d` & `7u5e` 真实全量 `ifd`（`L=4104, A=36286, 13 chains, msa=(1422,4104), tpl=(4,4104)`） | 全部张量 `fin=True`, `has_frame=all 1`, `is_ligand=all 0`, `atom_to_tokatom_idx ∈ [0,23]` | **排除**输入特征/链元数据异常 |
| **P2** | 真实 `6vrc`（`L=1186` RNP，含真实蛋白 MSA+4模板）完整 10-cycle trunk + diff + conf（4090 FP32） | 10 轮 `s_max=3454..3494`, `z_max=2604..2702`, `ranking_score=0.7875`, `ptm=0.8752`, `iptm=0.7656` | **排除**多轮回收范数发散与 `offload_large` 逻辑错误 |
| **P3** | 精确 `L=4104`（`numel=2.156B > 2^31`）算子：`LN(128)`、`LN(no_bias)`、`Linear(128→64)`、`ConfHead dist/pae/pde`、`z+z.T`、`col-slice +=`、`TriMul bmm`、`TriMul p[...,i:j]=pc`、`TriAttStart(chunk=4, inplace)`、`MSAPairWeightedAveraging`、`AttentionPairBias`、`sample_confidence` | 全部 `bad = 0`、`tail_diff = 0.0` | **排除** `> 2^31`（`< 2^32`）层与 `ConfidenceHead`/`sample_confidence` 本体 Bug |
| **P4** | **精确 `L=4104, N=256`（`numel = 4,311,760,896 > 2^32`）`F.layer_norm`（`DiffusionConditioning.layernorm_z`）** | **`bad = 16,793,600`（精确等于 `numel - 2^32`），`mean[2^24]==mean[0]`，`tail=NaN`** | **100% 实证锁定精确根因** |
| **P5** | 真实 `e850a6b1` 权重 **FP32 `L=4104` `prepare_cache_safe(row_chunk=256)`**（单卡 24GB 4090 实跑！） | **`bad = 0`, `tail_diff = 4.27e-4`（相对 `<1e-5`）, 峰值显存仅 `18.11 GiB`（原版 `48.2 GiB`）** | **100% 实证验证修复有效且省显存 `30 GiB`** |

---

## 三、`shared_code/eval_f0_v3.py` 预防性全量审计（提前拦截 6 处 H800 必然崩溃隐患）

若 H800 在 ~8 小时后直接用现版 `shared_code/eval_f0_v3.py` 对 `f0_dev_screen (99)` 全 4 臂评测，`7u5d` 与 `7u5e`（`L=4104`）将**100% 触发以下 6 处崩溃/隐患**：

| 编号 | 位置 | 隐患与估算显存/后果 | `long_target_safe_eval.py` 修复方案 |
|---|---|---|---|
| **B1** | `eval_f0_v3.py:230` (`prepare_cache`) | 触发与 Node C 相同的 PyTorch `2.7.1` `LayerNorm` `2^32` 回绕 `NaN` + `48.2 GiB` 峰值 | `prepare_cache_safe(..., row_chunk=512)` → **`0 NaN` + `18.1 GiB`** |
| **B2** | `rnet2_branch.py:318-406` (`forward_trunk`) | 硬编码 `inplace_safe=False` 且未 offload `relp(8.7G)/z_init(8.0G)/template(~12G)`；历史 `f0_raw_l2_diag` 已证实 80GB H800 在 `75.56 GiB` OOM | `forward_trunk_long_safe`（`L>2000` 自动 `inplace_safe=True` + CPU offload） |
| **B3** | `omniv21_modules.py:160` (`precompute_block_deltas`) | 在 `1a-V2A`/`1a-V2A+RNet2` 上一次性预分配 `12 × [4104,4104,128] = 96.4 GiB` 稠密张量 → **80GB H800 必炸 OOM**（实则仅 `60×60` RNA 对非零！） | `sparse_encode_2d_context` + `sparse_rfm_inject_block_`（`96.4 GiB → <2 MiB`，实测误差 `≤2.15e-6`） |
| **B4** | `omniv22_diffusion_modules.py:155` (`PreDiffusionRNAPairRefiner`) | 对全 `[4104,4104,128]` 跑稠密 SwiGLU + `einsum`（`>50 GiB`）→ **80GB H800 必炸 OOM** | `sparse_prediff_refine`（数学等价抽 `[60,60,128]` 子矩阵，`>50 GiB → <5 MiB`，误差 `≤1.91e-6`，非 RNA `0.0`） |
| **B5** | `rnet2_branch.py:264` & `eval_f0_v3.py:203` (`RNet2ResidualInjector`) | 常驻 `4.0 GiB` `z_rnet` + 对全 `[4104,4104,128]` 跑 MLP+LN（`24+ GiB`） | `sparse_rnet2_inject`（按需从 CPU 切活性 `z_mask`，`28+ GiB → <2 MiB`，误差 `≤1.91e-6`，非 RNA `0.0`） |
| **B6** | `eval_f0_v3.py:237-257`（扩散/置信度/选优） | Docstring 声称 `draw_bs=1 on L>2000` 但代码未实现（仍 `draw_bs=5`），未在 `ConfidenceHead` 前释放 `pair_z/p_lm/c_l`，且 `np.argmax(rscores)` 前无 `np.isfinite(rscores)` 断言 | `run_diffusion_and_confidence_long_safe`（真 `draw_bs=1`、即时释放 `pair_z/p_lm/c_l`、逐阶段 `assert_finite_chunked` 与 `np.isfinite(rscores)` 硬门禁） |

---

## 四、给 `agy_h800` / Node C 的 5 秒实机复核命令与交付清单

H800 上可直接用 5 秒复现原位 FP32 `uint32` 回绕（80GB H800 可直接分配 FP32 `[4104, 4104, 256]`）：
```bash
python3 -c '
import torch, torch.nn.functional as F
torch.use_deterministic_algorithms(True)
x = torch.randn(4104, 4104, 256, device="cuda", dtype=torch.float32)
y = F.layer_norm(x, (256,), torch.ones(256, device="cuda"), None, 1e-5)
print("tail NaN count:", (~torch.isfinite(y.view(-1, 256)[1<<24:])).sum().item())  # 精确 16,793,600!
'
```

**本目录可验证交付件**（`tests/test_long_safe_eval.py` 4/4 全绿通过，`26.5s`）：
- `long_target_safe_eval.py` — 零侵入即插即用模块（Node C 仅需 ~15 行接入 `prepare_cache_safe`；`eval_f0_v3.py` 仅需 ~45 行全量防 OOM/NaN）
- `proposed_eval_f0_v3_and_nodeC.patch` — 精确 `diff -u` 最小建议补丁（未触碰只读源码）
- `tests/test_long_safe_eval.py` + `unit_test_results.json` — 4 项 GPU 实测验收（含 `L=4104` 真实权重 FP32 实跑）
- `diag_report.json` + `DIAG_REPORT_7U5D.md` + `SHA256SUMS`
