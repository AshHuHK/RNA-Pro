import csv,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1]
def table(p):
    return csv.DictReader(p.open(),delimiter='\t')
def add(p,rank,panel):
    base,name,seed=p.parts[-3:]
    path=p/'raw.cif'
    root=T/'exp'/path.relative_to(T/'exp').parts[0]
    if panel=='rnp':base=root.name.split('_')[-1]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha[root]['./'+str(path.relative_to(root))]
    rows.append(dict(panel=panel,base=base,target=name,seed=seed,rank=rank,raw=str(path.relative_to(T)),sha256=sha[root]['./'+str(path.relative_to(root))]))
def sums(p):
    sha[p]={k:v for v,k in (ln.split('  ',1) for ln in (p/'SHA256SUMS').read_text().splitlines())}
sha={};rows=[]
W=D.parent/'hp3_w1_dev'
sums(W)
for r in table(W/'score/w0.tsv'):
    add(W/'integration/v4_a'/r['base']/r['target']/r['seed'],r['w0_rank'],'w0')
assert len(rows)==48
for b,name in [('v1def','native.tsv'),('v2','matrix.tsv')]:
    p=D.parent/('hp3_w2_foldbench_'+b)
    sums(p)
    for r in table(p/name):
        if r['name'] in ['fb04','fb05','fb06','fb07','fb08']:
            add(p/'results'/r['name']/r['seed'],r['rank'],'rnp')
assert len(rows)==len(set(q['raw'] for q in rows))==78
with open('manifest.tsv','x') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(rows)
