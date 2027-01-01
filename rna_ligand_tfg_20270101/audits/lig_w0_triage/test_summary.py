from summarize import *
placeholder={k:0 for k in set(basic+counters+errors+['low_cww','low_nc17','cww_true','nc17_true'])}
rows=[];outs={}
for b,k,arm in product(models,Q,arms):
    for i,seed in enumerate(seeds,1):
        z=dict(placeholder)
        z.update(base=b,target=k,arm=arm,seed=seed,rank=i,family=Y[k]['family'],geo2=i!=1,geo4=True,lrms=3.5/i,safe=(i==3 and k in list(Q)[:2]),pb_failed=[])
        z['valid']=z['geo2'] and z['safe']
        rows.append(z)
triage(rows,lambda name,z:outs.update({name:z}))
assert len(outs['top1'])==32 and len(outs['E_changes'])==64 and len(outs['sensitivity'])==108
for r in outs['panel']:
    if r['selection']=='top1':
        assert (r['valid'],r['any_valid'],r['C'],r['C_valid_gap'],r['d2_space_ok'])==(0,2,r['n'],2,True)
print('PASS')
