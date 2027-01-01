"""Post hoc failure diagnostics. All predictions, no references. Never select a pose."""
from lock import *
def rg(x):return float(np.sqrt(np.mean(((x-x.mean(axis=0))**2).sum(-1))))
rows=[]
for q in csv.DictReader((D/'ranks.tsv').open(),delimiter='\t'):
    k,s,a=q['target'],q['seed'],q['arm']
    r=load(W/'results'/k/s/'L0/meta.json')['n_rna']
    p=D/'poses/v2'/k/s/a
    note=load(p/'polish.json')
    for state in ['raw','with_rollback']:
        with np.load(p/(state+'.npz'),allow_pickle=False) as z:
            x=z['xyz'][0]
            c=x[z['atom_name']=="C1'"]
            assert z['xyz'].dtype==np.float32
            rows.append(dict(target=k,seed=s,arm=a,rank=q['rank'],state=state,
                        rna_rg=rg(x[:r]),lig_rg=rg(x[r:]),c1_rg=rg(c),
                        centers=float(np.linalg.norm(x[:r].mean(0)-x[r:].mean(0))),
                        rollback=note['rollback'],why=','.join(note['why']),
                        raw_nb20=note['raw']['nb20'],fixed_nb20=note['fixed_budget']['nb20'],
                        raw_link=note['raw']['link_bad'],raw_stereo=note['raw']['chem']['stereo_ok']))
write('shape.tsv',rows)
assert len(rows)==36
for row in rows:
    if row['state']=='raw' and row['rollback']:print(row)
