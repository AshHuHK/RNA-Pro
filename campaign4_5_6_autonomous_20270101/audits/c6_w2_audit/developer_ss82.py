"""Rescore §81 RNP development outputs. Hold apart from new RNP-Exp."""
from fold82 import *
from tabulate82 import sums
Q=D/'dev_verified'
def rescore(z):
    stop();name=z['target'];base=z['base'];s=int(z['seed']);rank=int(z['rank']);h=z['sha256']
    key=f'{base}_{name}_{s}';p=check(T/z['raw'],h);out=Q/'cases'/(key+'.json')
    if out.exists():return load(out)
    raw,extra=cif62.original(base,name,s)
    assert extra['source']==h and (rank,h)==ranks[base,name,s]
    top=prot.topology(raw);r=oldcase[name];y,mask=refds[name]
    sg=[i for i,(_,_,a) in enumerate(raw['keys']) if a=='SG']
    possible={tuple(sorted([i,j])) for i,j in itertools.combinations(sg,2) if np.linalg.norm(raw['xyz'][i]-raw['xyz'][j])<2.30}
    vs=[]
    for mode in ['raw','openmm','v4_allh','v42_allh','v42_rnp']:
        omm=mode=='openmm';a=omp[h] if omm else ap[h,mode]
        q=OM/a['output'] if omm else p if mode=='raw' else T/a['source']/'polished.cif'
        b=cif62.decode(name,check(q,a['output_sha']).read_bytes())
        assert raw['keys']==b['keys'] and raw['cat_sha']==b['cat_sha']
        u,detail=prot.inspect(raw,b,top,mode)
        x=dict(zip(b['keys'],b['xyz'],strict=True));g,_=physical62.measure(x,r['seq'])
        sh,_=shape62.shape(x,y,r,mask)
        score=dict(panel='DEV',key=key,name=name,base=base,seed=s,target=r['id'],rank=rank,mode=mode,status=a['status'],pose=a['output_sha'],**u,**g,**sh)
        prefix='out_' if omm else ''
        for f in ('safe','rr15','rr20','rp15','rp20','pp15','pp20','sugar1','sugar2','sugar3','sugar4','probe_clashes','safe_plus_pp'):
            assert int(a[prefix+f])==score[f],(key,mode,f,a[prefix+f],score[f])
        score['ss_below20']=sum(np.linalg.norm(b['xyz'][i]-b['xyz'][j])<2. for i,j in possible)
        score['ss_candidates']=len(possible)
        score['pp_excluding_ss']=u['pp_all20']-score['ss_below20']
        if not omm:
            assert int(a['pp_all20'])==score['pp_excluding_ss'] and int(a['new_pp_all20'])==u['pp_new20'],(key,mode,u,a['pp_all20'])
        score['i15_diff']=abs(sh['i15']-float(a[prefix+'i15']))
        score['fnat_diff']=abs(sh['fnat']-float(a[prefix+'fnat']))
        assert max(score['i15_diff'],score['fnat_diff'])<.00001
        vs.append(score)
    put(out,vs);return vs
if __name__=='__main__':
    ap={(v['raw_sha'],v['mode']):v for v in read(A/'eval/main/poses.tsv') if v['panel']=='rnp'}
    omp={v['input_sha']:v for v in read(OM/'eval/pairs.tsv') if v['panel']=='rnp'}
    ranks={(v['base'],v['code'],int(v['seed'])):(int(v['rank']),v['cif']) for v in read(B62/'ranks.tsv')}
    refds={f'fb0{i}':reference.ref(f'fb0{i}') for i in range(4,9)}
    todo=[r for r in read(A/'manifest.tsv') if r['panel']=='rnp'];vals=[]
    with ProcessPoolExecutor(2) as pool:
        for z in pool.map(rescore,todo):
            vals+=z
            print(stamp(),len(vals))
    assert len(vals)==150
    sm=sums(vals);tab(Q/'scores.tsv',vals);tab(Q/'summary.tsv',sm);lock(Q);print(stamp(),verify(Q))
