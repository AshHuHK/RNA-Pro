"""Measure frozen poses independently. Verify each saved state, changes and physical flags."""
from xphys import *
from concurrent.futures import ProcessPoolExecutor
def unpack(path):
    with np.load(path,allow_pickle=False) as v:return dict(v)
def calculate(job):
    k,h,p=job;stop();checkp(p,h)
    out=D/'xunique'/(h+'.json')
    if out.is_file():
        assert (load(out)['target'],load(out)['sha'])==(k,h)
        return h
    r=Z[k];arr=unpack(p);blocks=layout(arr,r)
    x,u=read_model(arr,r,blocks)
    m=assess(k,x,u)
    g,detail=safety(r,x,u,arr,blocks)
    assert g['probe_ok'] and not set(m)&set(g)
    m.update(g)
    m.update(valid=m['geo2'] and m['safe'],valid4=m['geo4'] and m['safe'],valid_narrow=m['geo2'] and m['safe_narrow'],
             valid_all=m['geo2'] and m['all_including_protein_safe'])
    put(out,dict(target=k,sha=h,m=m,detail=detail))
    return h
def entries(r):
    k=r['target'];s=r['seed'];base=r['base'];home=F[base]
    row=Z[k];p=checkp(group(home,k,s)/'raw.npz',r['raw_sha'])
    data=unpack(p);blocks=layout(data,row)
    methods=['v31']+(['v30'] if not row['protein'] and ',' not in row['seq'] else [])
    for ver in methods:
        folder=home/'poses'/k/str(s)/ver
        rec=load(folder/'polish.json')
        assert rec['code_sha']==sha(D/('hpolish_v3.py' if ver=='v30' else 'hpolish_v3_1.py'))
        assert (rec['version'],rec['raw_sha'],rec['copies'])==(ver,r['raw_sha'],int(row['n_lig']))
        assert rec['rollback']==bool(rec['why']) and rec['skipped']==rec['raw']['safe']
        assert rec['with_rollback_sha']==rec[('raw' if rec['rollback'] else 'fixed_budget')+'_sha']
        if rec['skipped']:assert rec['with_rollback_sha']==rec['raw_sha']
        for st in (['raw'] if ver=='v31' else [])+['fixed_budget','with_rollback']:
            h=rec[st+'_sha'];path=p if st=='raw' else checkp(folder/(st+'.npz'),h)
            arr=unpack(path)
            assert set(data)==set(arr) and all(eq(data[t],arr[t]) for t in data if t!='xyz')
            assert np.isfinite(arr['xyz']).all() and arr['xyz'].shape==data['xyz'].shape and arr['xyz'].dtype==np.float32
            dx=arr['xyz'][0].astype(float)-data['xyz'][0].astype(float)
            moves=[];shifts=[]
            for bl in blocks:
                j,l=bl['atoms'];z=dx[j:l];size=np.linalg.norm(z,axis=1).max()
                if bl['kind']=='protein':assert eq(data['xyz'][0,j:l],arr['xyz'][0,j:l])
                elif bl['kind']=='rna':assert size<1.48002
                else:
                    assert size<.22002 and np.linalg.norm(z-z.mean(0),axis=1).max()<.00002
                    shifts.append(z.mean(0))
                moves.append(size)
            if ver=='v30':assert np.linalg.norm(np.array(shifts)-shifts[0],axis=1).max()<.00002
            entry=dict(r,method='raw' if st=='raw' else ver,state=st,pose_sha=h,panel='X3' if row['protein'] else 'X4',
                       moves=moves,skip=st!='raw' and rec['skipped'],rollback=st!='raw' and rec['rollback'],why=rec['why'] if st!='raw' else [])
            gate=rec['raw' if st=='raw' or st=='with_rollback' and rec['rollback'] else 'fixed_budget']
            yield entry,path,gate
def run(base):
    states=[obj for r in load(D/('ranks_'+base+'.json'))['ranks'] for obj in entries(r)]
    assert len(states)==57
    jobs={r['pose_sha']:(r['target'],r['pose_sha'],path) for r,path,_ in states}
    print(base,len(states),len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:assert list(jobs)==list(pool.map(calculate,jobs.values()))
    final=[]
    for row,p,g in states:
        m=load(D/'xunique'/(row['pose_sha']+'.json'))['m']
        for a,b in [('full15','nb15'),('full20','nb20'),('bond_bad','bond_bad'),('safe','safe'),('tetra_fail','flipped'),('outside_narrow','narrow')]:
            assert m[a]==g[b],(p,a,m[a],g[b])
        for c in ('pb_pass','pb_complete','stereo_ok'):assert m[c]==g['chem'][c]
        for c in ('rl','rr','ll','rp','pl'):
            for suffix in ('15','20'):
                key=c+suffix
                if key in g:assert m[key]==g[key],(p,key,m[key],g[key])
        row.update(m);final.append(row)
        if row['rank']==1 and row['state']!='fixed_budget':
            print(*(row[t] for t in ('target','seed','method','safe','pb_pass','full20','pp20','probe_clashes')),round(m['lrms'],4),round(m['pli'],4))
    put(D/('xray_'+base+'.json'),final);table(D/('xray_'+base+'.tsv'),final)
if __name__=='__main__':run(sys.argv[1])
