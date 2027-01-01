"""Pin source files, original three seeds, data dates and W0 ranking before scoring."""
from common import *
import csv
sys.path.insert(0,str(D.parent/'if4_a65'))
import io_w0 as o
check()
assert not (D/'frozen.sha256').exists()
rows=o.rows(o.D/'seeds.tsv')
for k in sorted(o.W):
    assert o.day[k]==o.Y[k]['ordinal1'] and '2021-09-30'<o.day[k]<='2025-06-30'
    o.register(o.C/(k+'.cif'))
    o.reference(k)
    for model,folder in [('v2','lig_w0_v2'),('v1def','lig_w0_v1def')]:
        g=[r for r in rows if r['target']==k and r['base']==model and r['arm']=='L0']
        assert len(g)==3 and {int(r['seed']) for r in g}=={20270101,20270102,20270103}
        for r in sorted(g,key=lambda r:r['rank']):
            p=D.parent/folder/'results'/k/r['seed']/'L0/raw.npz'
            assert o.register(p)==r['raw_sha']
            print(k,model,r['seed'],r['rank'],r['raw_sha'],r['tape_sha'])
for file in (o.ROOT/'io_w0.py',o.T/'audits/if4_b66_review/GATES_IF4.md',o.ROOT/'proposal.md',
             D.parent/'hp3_w1_dev/dist/hpolish_rna-0.1.0-py3-none-any.whl'):o.register(file)
(D/'inputs.sha256').write_text(''.join(s+'  '+p+'\n' for p,s in sorted(o.seen.items())))
