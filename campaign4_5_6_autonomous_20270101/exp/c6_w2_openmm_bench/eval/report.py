"""Standalone output audit of the A2 batch and Chinese tables."""
from score import *
from collections import defaultdict
from math import isclose
import re

def audit():
    guard()
    batch=read(C/'manifest.tsv')
    measured=read(D/'pairs.tsv')
    frozen_roster=roster()
    assert len(batch)==len(measured)==len(frozen_roster)==65
    raw={r['case_id']:r for r in map(json.loads,(D/'raw.jsonl').read_text().splitlines())}
    post={r['case_id']:r for r in map(json.loads,(D/'out.jsonl').read_text().splitlines())}
    assert len(raw)==len(post)==65 and raw.keys()==post.keys()
    rchecks=[];crashes=[];workers=[]
    for origin,b,pair in zip(frozen_roster,batch,measured,strict=True):
        cid=b['case_id']
        assert all(origin[z]==b[z] for z in origin)
        assert all(pair[k]==b[k] for k in b)
        receipt=load(checked(C/b['receipt'],b['receipt_sha']))
        assert receipt['input_sha']==b['input_sha'] and receipt['status']==b['status']
        assert post[cid]['receipt_sha']==b['receipt_sha']
        if b['panel'] in ('monomer','rnp'):
            assert receipt['ohe_chains']==(['A'] if b['panel']=='monomer' else ['B'])
            block=gemmi.cif.read_file(str(C/b['input'])).sole_block()
            op3=[(c,i) for c,i,a in unpack(block,'label_asym_id label_seq_id label_atom_id') if a=='OP3']
            assert op3==[(receipt['ohe_chains'][0],'1')]
        pre=raw[cid]['metrics']
        assert not raw[cid]['check']['changed']
        q=dict(case_id=cid,status=b['status'],input_sha=b['input_sha'],receipt_sha=b['receipt_sha'],output_sha=b['output_sha'])
        if b['status']=='success':
            a,c=[gemmi.cif.read_file(str(checked(C/b[k],b[k+'_sha']))).sole_block() for k in ('input','output')]
            assert a.name==c.name and a.get_mmcif_category_names()==c.get_mmcif_category_names()
            for name in a.get_mmcif_category_names():
                aa,bb=[obj.get_mmcif_category(name,raw=True) for obj in (a,c)]
                if name=='_atom_site.':
                    for col in ('Cartn_x','Cartn_y','Cartn_z'):
                        del aa[col];del bb[col]
                assert aa==bb,(cid,name)
            m=post[cid]['metrics']
            for st,metrics in [('raw',pre),('out',m)]:
                assert metrics['flipped']==sum(metrics['sugar'+str(j)] for j in range(1,5))
                assert metrics['link_bad']==sum(metrics[x] for x in ('link_short','link_missing','link_break'))
                assert metrics['nb20']==metrics['rr20']+metrics['rp20']
                if b['panel']!='w0':
                    assert metrics['safe']==(sum(metrics[x] for x in ('link_bad','flipped','nb20','bond_bad'))==0)
                    assert metrics['safe_plus_pp']==(metrics['safe'] and not metrics['pp20'])
                assert metrics['clashscore']==1000*metrics['probe_clashes']/metrics['probe_atoms']
                assert float(pair[st+'_clashscore'])==metrics['clashscore']
                assert int(pair[st+'_safe'])==metrics['safe']
            assert receipt['platform']=='CPU' and receipt['context_properties']=={'Threads':'1','DeterministicForces':'true'}
            q.update(noncoord_match=1,heavy=receipt['n_heavy'],backbone_moved=m.get('backbone_changed'),
                     energy_drop=receipt['energy_before_kj_mol']-receipt['energy_after_kj_mol'])
            workers.append(receipt)
        else:
            assert post[cid]['status']==b['status'] and 'metrics' not in post[cid]
            assert not b['output'] and not pair['out_safe']
            if b['panel']=='w0' and b['status']=='param_fail':
                q.update(ccd=pre['ccd'],ccd_reported=int('('+pre['ccd']+')' in receipt['error']))
            crashes.append(cid)
        rchecks.append(q)
    assert set(crashes)=={r['case_id'] for r in read(D/'failures.tsv')}
    assert all(all(r[k]==workers[0][k] for k in ('python','openmm','seed','xml_sha','method_sha','constraints','nonbonded',
                      'restraint_k_kcal_mol_A2','max_iterations','tolerance_kj_mol_nm')) for r in workers)
    save(D/'checks.tsv',rchecks)
    sums=load(D/'summary.json')
    for g in sums:
        rows=[p for p in measured if p['panel']==g['panel'] and g['base'] in ('combined',p['base'])]
        ok=[p for p in rows if p['status']=='success']
        assert len(rows)==g['n'] and len(ok)==g['success']
        assert sum(p['status']=='param_fail' for p in rows)==g['param_fail']
        assert sum(p['status']=='crash' for p in rows)==g['crash']
        assert median(float(p['elapsed_s']) for p in rows)==g['wall_median_s']
        assert sum(int(p['out_safe']) for p in ok)==g['safe_yield']
        for col in ('rr20','rp20','pp20','link_bad','narrow','flipped','bond_bad','probe_clashes','safe','safe_plus_pp'):
            assert sum(int(p['raw_'+col]) for p in rows)==g['raw_all_'+col]
            if ok:
                assert sum(int(p['raw_'+col]) for p in ok)==g['raw_paired_'+col]
                assert sum(int(p['out_'+col]) for p in ok)==g['out_'+col]
        for col in ('r30','c1','p15','i15','fnat','clashscore'):
            if 'out_'+col in g:
                assert isclose(mean(float(p['delta_'+col]) for p in ok),g['delta_'+col],abs_tol=1e-10)
    return sums,workers[0],rchecks,measured,raw

def name(g):
    title={'rnp':'RNP','w0':'W0','monomer':'单体'}[g['panel']]
    return title+' '+('合计' if g['base']=='combined' else g['base'])
def pair(g,k):
    return str(g['raw_paired_'+k])+' → '+str(g['out_'+k])
def metrics(g,k):
    if 'out_'+k not in g:return '—'
    return f"{g['raw_paired_'+k]:.5f} → {g['out_'+k]:.5f} ({g['delta_'+k]:+.5f})"
def table(head,rows):
    line=lambda r:'| '+' | '.join(map(str,r))+' |'
    return '\n'.join([line(head),line(['---']*len(head)),*(line(r) for r in rows)])
def report():
    sums,rec,checks,rows,raw=audit()
    ok=[g for g in sums if g['success']]
    rnp=[g for g in ok if g['panel']=='rnp']
    w0=next(g for g in sums if g['panel']=='w0')
    params=sum(c.get('ccd_reported',0) for c in checks)
    fails=Counter((r['panel'],r['status'],r['stage'],r['error_type']) for r in rows if r['status']!='success')
    breaks=Counter(r['status'] for r in rows)
    summary=table(['面板','尝试','成功','参数失败','崩溃','原始安全','交付安全 / 尝试','全部耗时中位 s','成功耗时中位 s'],
        [[name(g),g['n'],g['success'],g['param_fail'],g['crash'],g['raw_all_safe'],
          f"{g['safe_yield']}/{g['n']}",f"{g['wall_median_s']:.3f}",f"{g['success_wall_median_s']:.3f}" if g['success'] else '—'] for g in sums])
    safety=table(['面板','配对 n','安全','含蛋白内安全','RNA 内','RNA–蛋白','蛋白内','安全丢失 / 获得'],
        [[name(g),g['success'],*[pair(g,x) for x in ('safe','safe_plus_pp','rr20','rp20','pp20')],
          f"{g['safety_loss']} / {g['safety_gain']}"] for g in ok])
    chemical=table(['面板','C1′','C2′','C3′','C4′','核苷内坏键','O3′–P 缺失','<1.3 Å','>2 Å','窄窗外'],
        [[name(g),*[pair(g,x) for x in ('sugar1','sugar2','sugar3','sugar4','bond_bad','link_missing','link_short','link_break','narrow')]] for g in ok])
    probe=table(['面板','Probe 严重碰撞对总数','对数增加 / 减少 / 相同','平均 clashscore','clashscore 增加'],
        [[name(g),pair(g,'probe_clashes'),f"{g['inc_probe_clashes']} / {g['dec_probe_clashes']} / {g['success']-g['inc_probe_clashes']-g['dec_probe_clashes']}",metrics(g,'clashscore'),g['inc_clashscore']] for g in ok])
    acc=table(['面板','RNA lDDT30','C1′ RMSD Å','界面 lDDT15','Fnat'],
        [[name(g),*[metrics(g,x) for x in ('r30','c1','i15','fnat')]] for g in ok])
    prot=table(['面板','蛋白 lDDT15','蛋白 CA RMSD Å','蛋白对齐后 RNA C1′ RMSD Å','主链与 CB 最大位移 Å','侧链最大位移 Å','新增蛋白内重撞 / 涉及轨数'],
        [[name(g),*[metrics(g,x) for x in ('p15','ca','dock_c1')],f"{g['max_backbone_move']:.4f}",f"{g['max_sidechain_move']:.4f}",f"{g['new_pp_pairs']} / {g['new_pp_cases']}"] for g in rnp])
    err=table(['面板','状态','阶段','错误类型','条数'],[[*k,v] for k,v in sorted(fails.items())])
    maxima={k:max(abs(q['check'][k]) for q in raw.values() if k in q['check']) for k in
            ('delta_c1','delta_i15','delta_r30','delta_fnat','delta_probe','delta_clashscore') if any(k in q['check'] for q in raw.values())}
    post={r['case_id']:r for r in map(json.loads,(D/'out.jsonl').read_text().splitlines())}
    exceptions=[];rates=[]
    for r in rows:
        if r['status']!='success':continue
        if r['panel']=='monomer' and not int(r['out_safe']):
            d=post[r['case_id']]['details']
            flips=', '.join(str(i)+a for i,a,v in d['sugar'])
            bonds=', '.join(f'{i} {a}–{b} {v:.4f} Å' for i,a,b,v in d['bond_errors'])
            exceptions.append([r['target'],r['seed'],r['raw_safe'],r['out_rr20'],flips or '—',bonds or '—'])
        if float(r['delta_clashscore'])>0:
            rates.append(f"{r['case_id']} 的 Probe 严重碰撞对 {r['raw_probe_clashes']} → {r['out_probe_clashes']}，补氢后原子数 {r['raw_probe_atoms']} → {r['out_probe_atoms']}，clashscore {float(r['raw_clashscore']):.4f} → {float(r['out_clashscore']):.4f}。")
    assert len(exceptions)==sum(g['success']-g['out_safe'] for g in ok if g['panel']=='monomer')
    bad_mono=table(['靶标','种子','初始安全','RNA 内重撞','翻转中心','异常键'],exceptions)
    gtps='、'.join(sorted(k for k,v in META.items() if v['scope']=='terminal_GTP'))
    lines=[
      '# OpenMM 独立离线基准评测',
      f"共 {len(rows)} 次尝试，成功生成结构 {breaks['success']} 次，参数化失败 {breaks['param_fail']} 次，崩溃 {breaks['crash']} 次。仅计主运行，重复性复验不进入分母。",
      '## 运行覆盖与分母',summary,
      '计时用外层启动到进程返回的单次墙钟时间，包括加载和参数化。并行批处理时可能有资源竞争。RNP 合计行与两个底座分行重复展示，不能再相加。交付安全率以所有尝试作分母。下列配对表仅统计有输出的轨迹，箭头左侧为同一批输入。没有输出的轨迹不赋予几何分数，也不拿输入坐标代替。',
      err,
      f"W0 v2 L0 只使用冻结原生 Top1。{params}/{w0['n']} 条错误消息直接指明对应 CCD 配体模板。逐条错误见 failures.tsv，回执路径见 pairs.tsv。这里衡量原生 XML 直接接纳这些输入的能力。配体补氢、专用小分子模板和其他参数化流程未经测试。",
      '## 重原子几何和手性',safety,chemical,
      '安全统计以轨迹计，碰撞、错误键、错误中心均以事件计。安全要求 RNA 内及 RNA–蛋白界面无 <2 Å 非键重撞、四中心手性无错、核苷内键在 [1,2] Å、相邻 O3′–P 无缺失且在 [1.3,2] Å。单独列出含蛋白内重撞门的安全数。窄窗 [1.52,1.70] Å 用作诊断。蛋白内与 RNA 内各排除同残基及相邻 C–N 或 O3′–P 连接。W0 另要求 RNA–配体与配体内几何、PoseBusters 0.7.1 和立体化学全部通过。',
      '蛋白内门仅统计异残基、非相邻肽键的蛋白重原子碰撞。两种安全率均未检验蛋白全部共价键、手性和芳香平面。蛋白移动量单列，不并入安全率。',
      '### 输出未通过几何门的单体轨迹',bad_mono,
      '## RNA-only Reduce/Probe',probe,*rates,
      '沿用冻结 Reduce 补氢与 Probe 筛选。严重碰撞对去重并排除标为氢键的对，重叠阈值 0.4 Å。clashscore 为每千个加氢后原子的碰撞对数。分母随补氢结果变化，因此同时给出原始对数和标准化分数。',
      '## 参考结构精度与位移',acc,prot,
      '均值按轨迹等权，括号内为输出减输入。用共同重原子和固定序号，RNA C1′ 与蛋白 CA 分别 Kabsch 对齐。lDDT 在参考距离半径内、不同残基的无序原子对上，按严格小于 0.5、1、2、4 Å 的距离误差求平均。Fnat 是参考中以任一重原子距离 <5 Å 定义的跨链接触残基对保留率。主链与 CB 包括 N、CA、C、O、CB，最大位移按原始绝对坐标计算。蛋白内新增碰撞按原子对集合差统计。',
      '## 首位核苷与链标号',
      '逐条核验 RNA 的首位均保留 OP3，单体为链 A，RNP 为链 B，首位均按标签 1 编号。OpenMM 建模时将该 OP3 暂放于 OHE 封端残基 0，与首位 P 成键并指定 HOP3 补氢。输出映回原始 OP3 标签。离线评测与 Reduce/Probe 直接使用输出重原子，不传入 OpenMM 生成的氢，也不删除首位。RNP 蛋白为链 A。提取 RNA 后按冻结工具要求以单链 A 送入 Probe，序号保持一基。',
      f'{gtps} 的公开参考首位是 GTP。按旧链 A 规则将首位 PA、O1A、O2A 分别映为 P、OP1、OP2，只保留标准 G 的键表原子。此步骤只用于参考精度配对。RNP 采用旧掩码固定标签，未做链重排或序列位移。',
      '## 复算边界',
      f"OpenMM {rec['openmm']}，解释器 `{rec['python']}`。单线程 CPU，DeterministicForces=true，力场 {' + '.join(rec['forcefield'])}，pH {rec['pH']}，真空 NoCutoff，HBonds 约束，重原子锚定 {rec['restraint_k_kcal_mol_A2']} kcal/mol/Å²，最多 {rec['max_iterations']} 步，容差 {rec['tolerance_kj_mol_nm']} kJ/mol/nm。OpenMM 使用 CPU 原生内部精度，重原子输入、输出与评测的坐标矩阵均为 FP32。成功表示返回有限坐标并通过布局核验，没有独立的收敛证明。",
      f"65 个归档原始输入与实际运行输入指纹一致。成功输出复核全部非坐标 CIF 字段、重原子坐标哈希及单线程回执。旧版几何、四中心、Probe 计数逐项无差异。FP32 与历史实现的原始最大绝对差如下。",table(['字段','最大绝对差'],[[k.removeprefix('delta_'),f'{v:.8g}'] for k,v in maxima.items()]),
      '各面板均为既有预测，种子间不独立。这些配对描述不能外推至新家族。']
    write(D/'REPORT.md','\n\n'.join(lines)+'\n')
    outputs='score.py finish.py report.py README.md REPORT.md raw.jsonl raw_check.tsv out.jsonl pairs.tsv summary.tsv summary.json targets.tsv failures.tsv checks.tsv'.split()
    write(D/'artifacts.sha256',''.join(sha(D/f)+'  '+f+'\n' for f in outputs))
    print('Crosschecks passed',len(rows),sha(D/'artifacts.sha256'))
if __name__=='__main__':report()
