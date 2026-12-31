# §389　给 4090 作者的最小复现和验收条件

在获准的个人可写目录运行以下命令。仅创建一个新子目录，使用 CPU，在普通和优化模式各跑一次。不会重置 W17b 的任何目录。

```bash
bash /inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_388/isolated389.sh
```

已从空目录独立复验，两个 JSON 均为 `f7ed0eb24a08285c7cec8d1bfe6c3867c33a6b6e217aada7a51e598a9e003522`。脚本专用于原封包，修复版把下列现象改为应拒绝的负例。不要覆盖原始封包。

## 1　把实际读取的链缓存纳入版本核验

- 入口在 src/consume381.py 的 resolve_template_version、install_template_version_gate 与 audit_templates。worker 第 433–438 行安装门禁，第 773 行生成回执，消费端第 824–825 行复核。Protenix 的 template_utils.py 第 685–691 行在启用缓存时实际加载的是按条目和链命名的 PKL。模板回执只绑定旁边的 mmCIF。
- 最小例采用 §383 已选中的 7og4 / 6spb_4。隔离副本使用真实命中处理器和单命中选择夹具，固定真实外部证明、查询日、截止日、链和 mmCIF。只令临时链缓存中一个数值出现偏差。缓存摘要从 `9b358919…` 变为 `1927e801…`，返回特征摘要从 `b63bfc06…` 变为 `22614154…`，最大绝对差 0.1246490478515625 Å。两次 require_content_sha=True 都通过，整份模板回执摘要同为 `4a6a6603…`。当前封存缓存本身经独立重算全部匹配。
- 恢复对照只给个人副本中的 mmCIF 增加注释。旧回执在新门禁下被拒，符合预期。但同进程文件大小变化后和新门禁都可对新内容重发回执。训练器第 840–864 行 manifest_contract 没有固定模板快照，恢复第 925–943 行无法仅凭该合同验证事前一致性。已有完整输入摘要和同一步重放能抓住有基准的变化。本例测试到选择和消费回执层，未声称实际 DDP 同步重放能通过被改动的输入。
- **修复建议**　外部固定正选模板快照。逐链绑定条目、区分大小写的实际链名、mmCIF 摘要、获核验的缓存字节摘要、首次修订日及解析器版本。用同一份经过校验的字节做解析，或者直接从受信 mmCIF 在线构造。将快照摘要带入授权、预检、worker、消费与恢复合同。检查日期取值、回执链名与实际来源一致。缓存独改、链错配、同日换内容后重新出具回执、恢复时切换快照均应在使用前拒绝。保留全部 69 条正例。如需历史等价证明，同样通过外部锚绑定。

## 2　修正在线测试中的空循环

tests/harnesses/consumer_on_cases.py 第 113–120 行累计了 checked_templates，但内层遍历 cr.get("selected_templates", [])。实物是 chain_records[].templates[]，日期键为 effective_release_date 和 cutoff。四份结果原循环执行次数全为 0。此次独立按真实键复核都通过。可在原封包根目录执行下面的只读复现。

```bash
python3 -B - <<'PY'
from pathlib import Path
import json
for p in sorted(Path('tests/regression_runs').glob('*online_*/*on_cases.json')):
    d = json.loads(p.read_bytes())
    chains = [c for r in d['rows'] if r['id'].startswith('online_')
              for c in r['evidence']['template_receipt']['chain_records']]
    print(p.name, len(chains), sum(len(c.get('selected_templates', [])) for c in chains),
          sum(len(c['templates']) for c in chains))
PY
```

两行均应得到 19、0、69。修复版用必填键，逐链核 n_selected、日期、ID、SHA 及选择摘要，逐槽核 checked_templates 和 checked_chains，并与独立基准 26 / 19 / 69 对齐。增加漏一条、错摘要、晚一天、缺字段负例。不可用默认空表或空日期掩盖漏验。

## 额外建议

consume381.check_injection 对 host_rms=0.5、residual_rms=0.4、自报 ratio=0.1、cap=0.75 的不一致回执未拒。可按运行时 residual / max(host, 1e-12) 重算并核非负有限性。底层分支本身已用真实计算值判限，现有测试没有发现训练越限。此项作为独立校验增强。

修订包请另封摘要、保留两轨回归和独立读回。Stage 2 生产 HOLD。待 Node A 第 2,500 步获准空窗，用完整 crop=512 与双 H800 运行三步学生和重放。实际耗时以现场为准，尚需另行生产授权。
