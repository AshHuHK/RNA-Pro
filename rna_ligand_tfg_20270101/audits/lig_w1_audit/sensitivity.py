"""Descriptive control checks using verified tables. Repeated seeds are not independent families."""
from pathlib import Path
import csv,os,json,statistics,collections
from statistics import mean
X=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and not (X/'SHA256SUMS').exists()
def load(p):return json.loads((X/p).read_text())
def records(p):return list(csv.DictReader((X/p).open(),delimiter='\t'))
g=records('budget.tsv')
for a,b in [('Diag_Oracle_cWW_NC17_TFG','Diag_J_2D_shuf'),('Diag_Oracle_PocketFootprint_TFG','Diag_J_wrong_pocket')]:
    def get(n):return {(r['target'],r['seed']):float(r['applied']) for r in g if r['arm']==n}
    l,r=get(a),get(b)
    items=[l[i]/r[i] for i in sorted(r)]
    print(a,len(items),round(min(items),5),round(mean(items),5),round(max(items),5),'outside10%',sum(abs(x-1)>.10 for x in items))
for a in records('tables/omit_family.tsv'):
    if a['method'] in ('2D','pocket') and a['selection']=='paired' and a['baseline']=='native' and a['state']=='with_rollback':
        print('omit',a['omit'],a['method'],*(round(float(a[k]),5) for k in ['d_pli','d_lddt30','d_lrms','d_cww_f1','d_nc17_f1']))
v=load('poses.json')
for a in ('Diag_Oracle_cWW_NC17_TFG','Diag_Oracle_PocketFootprint_TFG','Diag_J_2D_shuf','Diag_Compress','Diag_J_wrong_pocket','Diag_J_wrong_pocket_relaxed'):
    t=[r for r in v if r['arm']==a and r['state']=='with_rollback']
    def diff(k):
        return [r[k]-next(q[k] for q in v if q['arm']=='NoForce' and all(q[z]==r[z] for z in ['state','target','base','seed'])) for r in t]
    alarms=[r['target'] for r,c,d in zip(t,diff('c1'),diff('lddt30')) if c>=2 or d<=-.1]
    print('paired',a,len(t),'L<4',sum(r['geo4'] for r in t),'safe',sum(r['safe'] for r in t),'valid',sum(r['valid'] for r in t),'L improved',sum(d<0 for d in diff('lrms')),'alarm',len(alarms),dict(collections.Counter(alarms)))
for m in ('v2','v1def'):
    rows=[r for r in v if r['base']==m and r['arm']=='NoForce' and r['state']=='with_rollback' and r['rank']==1]
    print('D4 top1',m,'safe',sum(q['safe'] for q in rows),'strict',sum(q['valid'] for q in rows),'probe',sum(q['probe_clashes'] for q in rows),'outside',[(q['target'],q['min_link'],q['max_link']) for q in rows if q['outside_narrow']])
for native in (True,False):
    selected=[q for q in records('geometry_moves.tsv') if (q['arm']=='NoForce')==native]
    changed=[r for r in selected if r['accepted']=='True']
    print('native',native,len(selected),len(changed),'rolled',sum(r['rollback']=='True' for r in selected),'max accepted shift RNA,L,nonrigid',*(max(float(q[k]) for q in changed) for k in ['fixed_rna_max','fixed_lig_max','lig_shift_scatter']))
