"""Markdown tables are generated from unrounded determinations, with sensitivity sets kept apart."""
from facts import *
def fmt(x):
    return '—' if x is None else f'{x:.6f}' if isinstance(x,float) else str(x)
def render():
    tab=load(D/'summary.json')
    parts=['# §62 官方 CIF 交付文件复评','', '每行按原始排名取首选或全部种子。首选已经包含在全部种子内。四层各自成表，互不合并。无可用分母记为 —。RNA 和蛋白内采用不同残基非键规则，界面计所有 RNA 与蛋白重原子对。碰撞列按 <1.5 / <2.0 Å 排列。宽窗安全排除固定蛋白内部，窄窗安全另计。Probe 只测 RNA，clashscore 为按结构平均。','',
           'C1′ 是 RNA 自拟合 RMSD，单位 Å。RNA 用 lDDT30，蛋白、复合物、界面用 lDDT15。Fnat 为界面 5 Å 参考残基接触召回率，按结构平均。cWW 和 NC17 为 RNApolis、FR3D 的有向交集微平均 F1。表内仅展示六位小数，严格门按原始数值判定。']
    for code,title in [('RNA','主单体 8UPT、9G7C'),('RNP','主界面 8THQ、7YEY、8EY7、8H1B、8WZC'),('related','附加 8FB3 开发同族'),('partial','附加 7WKP 缺坐标界面')]:
        parts+=['','## '+title,'']
        for cols in [
          [('n','份数'),('safe','安全'),('safe_narrow','窄窗安全'),('rr','RNA 内'),('rp','界面'),('pp','蛋白内'),('link_short','短键'),('link_break','断链'),('narrow','窄窗外'),('flipped','翻转'),('bond_bad','内键异常'),('probe_clashes','Probe'),('clashscore','clashscore')],
          [('r30','RNA'),('c1','C1′'),('joint_cww_f1','cWW'),('joint_nc17_f1','NC17'),('p15','蛋白'),('c15','复合物'),('i15','界面'),('fnat','Fnat'),('fnat_reverse','反序'),('fnat_shift','错位')]]:
            parts+=['| 底座 | 选择 | 模式 | '+' | '.join(v for key,v in cols)+' |','|---|---|---|'+'---:|'*len(cols)]
            for r in tab:
                if r['panel']!=code:continue
                l=[r['base'],'首选' if r['selection']=='top1' else '全部',r['mode']]
                for key,v in cols:
                    if key in ('rr','rp','pp'):l.append('/'.join(str(r[key+typ]) for typ in ('15','20')) if key=='rr' or code in ('RNP','partial') else '—')
                    else:l.append(fmt(r.get(key)))
                parts+=['| '+' | '.join(l)+' |']
            parts+=['']
    fn=D/'TABLES.md';contents='\n'.join(parts)+'\n'
    if fn.exists():assert fn.read_text()==contents
    else:
        guard(fn)
        with fn.open('x') as f:f.write(contents)
if __name__=='__main__':render()
