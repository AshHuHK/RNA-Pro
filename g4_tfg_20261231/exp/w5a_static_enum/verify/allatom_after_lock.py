"""Raw safety after selection. Polished metrics are read from the locked features."""
import sys,csv,json,os,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
assert os.environ['CUDA_VISIBLE_DEVICES']==''
HERE=Path(__file__).resolve().parent
W=HERE.parent
D=W.parents[1]
sys.path.insert(0,str(W/'cpu'))
from checks import evaluate
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def one(item):
    n,s,r,seq=item
    d=W/r['path']
    assert digest(d/'SHA256SUMS')==r['manifest_sha256']
    meta=json.loads((d/'meta.json').read_bytes())
    _,_,raw,pr=evaluate(d,'raw',seq)
    m=[]
    for state,gate,probe in [('raw',raw,pr),('polished',r['gates'],r['probe'])]:
        changes={k:[v,meta[state][k]] for k,v in gate.items() if k not in ('ccd_min','ccd_max') and v!=meta[state][k]}
        m.append(dict(id=n,slot=s,state=state,**gate,**probe,gpu_differences=json.dumps(changes)))
    return m
def main():
    sel=W/'selection/selections_locked.json'
    assert digest(sel)+'  selections_locked.json' in (W/'selection/SHA256SUMS').read_text().splitlines()
    doc=json.loads(sel.read_bytes())
    seqfile=D/'audits/b03_panel_audit/runlist_Post21.tsv'
    assert digest(seqfile)=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
    with seqfile.open() as f:seq={r['id']:r['sequence'] for r in csv.DictReader(f,delimiter='\t')}
    jobs=[(n,int(s),r,seq[n]) for n,z in doc['targets'].items() for s,r in z['slots'].items()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=[row for pair in pool.map(one,jobs) for row in pair]
    assert len(rows)==200
    with (HERE/'safety.tsv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('differing gates',[(r['id'],r['slot'],r['state'],r['gpu_differences']) for r in rows if r['gpu_differences']!='{}'])
    for state in ('raw','polished'):
        for group,include in [('F',[0]),('P6',range(1,7)),('Ext2',[7,8]),('all',range(9))]:
            subset=[r for r in rows if r['slot'] in include and r['state']==state]
            keys=['all_clash_lt15','all_clash_lt20','ion_clash_lt15','ion_clash_lt20','o3p_lt13',
                  'o3p_gt2','o3p_missing','c1_chirality_nonpos','ccd_bond_outliers','all_safety_ok']
            print(group,state,len(subset),{k:sum(r[k] for r in subset) for k in keys},
                'clashscore',np.mean([r['clashscore'] for r in subset],dtype=np.float32),
                'nonzero',sum(r['clashscore']>0 for r in subset))
if __name__=='__main__':main()
