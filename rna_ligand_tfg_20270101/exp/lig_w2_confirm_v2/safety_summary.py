"""Aggregate prediction-only safety, with ranking frozen by native scores."""
import csv,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def table(name):return list(csv.DictReader((D/name).open(),delimiter='\t'))
order={(q['id'],q['seed']):int(q['rank']) for q in table('matrix.tsv')}
assert len(order)==12
rows=table('decisions.tsv')
for name,a in [('all',rows),('top1',[r for r in rows if order[r['id'],r['seed']]==1])]:
    print(name,len(a),'seed',[(r['id'],r['seed']) for r in a if order[r['id'],r['seed']]==1])
    for s in ['raw','fixed','accepted']:
        print(s,{q:sum(int(r[s+'_'+q]) for r in a) for q in ['nb15','nb20','narrow','flipped','bond_bad','lig_chiral_fail','lig_ez_fail']},
              {q:sum(r[s+'_'+q]=='True' for r in a) for q in ['safe','pb_pass','pb_complete']})
print('max_move',max(float(q['max_move']) for q in rows),'lig_internal',max(float(q['shape_error']) for q in rows))
