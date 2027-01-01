"""Replay local derivations and validate a representative transform using no writes."""
import base,runpy,io,csv,json
from base import D
verified=[]
def check(file,rows):
    rows=list(rows)
    s=io.StringIO()
    w=csv.DictWriter(s,list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n')
    w.writeheader()
    for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if type(v) in (list,dict,tuple) else v for k,v in r.items()})
    assert s.getvalue().encode()==(D/file).read_bytes(),file
    verified.append(file)
assert not (base.T/'STOP').exists() and not (base.T/'PAUSE').exists()
base.table=check
base.guard=lambda:None
from assembly import expr,check1
assert expr('(1-2)(3,4)')==[('1','3'),('1','4'),('2','3'),('2','4')]
retained={r["id"] for file in ('train.tsv','internal_dev.tsv') for r in base.read(file)}
def raw(r):
    return {k:(json.dumps(v) if type(v) in (list,dict) else str(v) if v is not None else '') for k,v in r.items()}
assemblies={r['id']:r for r in base.read('assembly.tsv')}
ligands=base.read('ligands.tsv')
for r in base.read('census.tsv'):
    k=r['id']
    if k not in retained:continue
    a,v=check1(r)
    assert all(assemblies[k][n]==val for n,val in raw(a).items())
    q=[z for z in ligands if z['id']==k]
    assert len(v)==len(q) and all(all(t[n]==val for n,val in raw(s).items()) for s,t in zip(v,q))
for script in ('clean','split','contrasts','census_report'):
    runpy.run_path(str(D/(script+'.py')),run_name='__main__')
assert len(retained)==51 and len(verified)==14
print('Matched',len(retained),'assemblies and ligand tables. Matched derived TSV files',len(verified),verified)
