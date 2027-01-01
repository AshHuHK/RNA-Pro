"""Inventory and ranking without any reference data. All trajectories are required."""
from common import *
NATIVE=E/'lig_w0_v2'
V2='8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'
V1='2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04'
H='d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6'
CONF='84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'
ION='39e7f35a3fce56bf6dae4fd6b45506c69e917348090e416328b1ec7144e90b06'
SEEDS=list(range(20270111,20270114))
def tape_prefix(x,y):
    with np.load(x/'tape.npz',allow_pickle=False) as a,np.load(y/'tape.npz',allow_pickle=False) as b:
        assert set(a)==set(b)
        for key in a:
            v=b[key]
            if key in ('eps0','eps'):
                assert v.shape[-2]==a[key].shape[-2]+2
                v=v[...,:-2,:]
            assert eq(v,a[key]),key
    with np.load(x/'raw.npz',allow_pickle=False) as a,np.load(y/'raw.npz',allow_pickle=False) as b:
        assert all(eq(a[k],b[k][:-2]) for k in a if k!='xyz')
def gate(path,base):
    verify(path)
    z=load(path/'gate.json')
    assert z['verified_after']==z['verified_before']==4174 and sha(path/'tape.npz')==z['tape_sha']
    assert len(z['native_input_sha256'])==len(set(z['native_input_sha256']))==200
    n=np.load(path/'native.npy',allow_pickle=False)
    assert n.dtype==np.float32 and np.isfinite(n).all()
    for key,v in [('full',200),('window',66)]:
        w=z[key];assert w['max_diff']==0 and w['vjps']==v and w['exact_steps']==w['updates']==200
        assert w['max_force_grad_dx']==[0,0,0] and w['input_sha256']==z['native_input_sha256']
        assert eq(np.load(path/(key+'.npy'),allow_pickle=False),n)
    if base:
        assert sha(base/'tape.npz')==z['tape_sha'] and load(base/'steps.json')==z['native_input_sha256']
        with np.load(base/'raw.npz',allow_pickle=False) as d:assert eq(n,d['xyz'])
    return dict(gate=str(path.relative_to(T)),sha=sha(path/'SHA256SUMS'),tape=z['tape_sha'],exact=True,steps=200)
def check_host(job,weights):
    v=load(job/'host.json')
    assert v['sha256']==weights and not any(v[k] for k in ['template','msa','rna_msa','tf32'])
    assert (v['dtype'],v['math_sdpa'],v['cycles'],v['batch'],v['steps'],v['verified_before'])==('fp32',True,10,1,200,4174)
def confidence(d):
    c=load(d/'raw_conf.json');r=c['ranking_score']
    assert math.isfinite(r) and r==c['summary_confidence']['ranking_score']
    return r
def rank(rows):
    groups=collections.defaultdict(list)
    for row in rows:groups[row['base'],row['target'],row['arm']].append(row)
    for (m,k,a),g in groups.items():
        assert len(g)==len(set(r['seed'] for r in g))==3
        for j,r in enumerate(sorted(g,key=lambda t:(-t['score'],t['seed'])),1):r['rank']=j
def host(p,model,ion=False):
    inp=p/('ion_inputs.tsv' if ion else 'confirm_inputs.tsv')
    assert sha(inp)==(ION if ion else CONF)
    out=[];inputrows=read(inp)
    for r in inputrows:
        k=r['id']
        for seed in SEEDS:
            group=p/'results'/k/str(seed)
            for arm in (('RNA','RNA_MG2') if ion else ('L0',)):
                d=group/arm;verify(d);z=load(d/'meta.json')
                assert (z['seed'],z['name'],z['arm'],z['weights'])==(seed,k,arm,V2 if model=='v2' else V1)
                assert z['seq_sha']==digest(r['seq'].encode()) and z['roster_sha']==sha(inp)
                assert z['n_mg']==(2 if arm=='RNA_MG2' else 0)
                assert z['n_lig']==0 if ion else z['n_lig']>0
                for f,key in [('input.json','input_sha'),('features.json','features_sha'),('steps.json','trace_sha'),('tape.npz','tape_sha'),('raw.npz','raw_sha'),('raw_conf.json','conf_sha')]:
                    assert sha(d/f)==z[key]
                assert len(load(d/'steps.json'))==200 and z['updates']==200 and z['vjps']==0
                with np.load(d/'raw.npz',allow_pickle=False) as a:
                    assert a['xyz'].dtype==np.float32 and a['xyz'].shape==(1,z['atoms'],3) and np.isfinite(a['xyz']).all()
                    assert all(digest(a[n].tobytes())==sig for n,sig in z['atoms_sha'].items())
                out.append(dict(base=model,target=k,arm=arm,seed=seed,score=confidence(d),raw_sha=z['raw_sha'],tape_sha=z['tape_sha'],
                          order=z['atom_order_sha'],features=z['features_sha'],input_sha=z['input_sha']))
            if ion:tape_prefix(group/'RNA',group/'RNA_MG2')
    rank(out)
    return out
def check_run(p,job,rows,wt):
    verify(job);check_host(job,wt)
    v=load(job/'verified.json');assert v['verified_after']==4174 and len(rows)==len(v['inventory'])
    for r in v['inventory']:assert verify(p/r['path'])==r['sha']
def lock_ions():
    p=I/'v2d2a';rows=host(I,'v2',True);check_run(I,p,rows,V2)
    gs=[gate(p/n,I/'results/8ITS/20270111'/n.removesuffix('_paired') if n.endswith('_paired') else None) for n in ['RNA_paired','RNA_MG2_native','RNA_MG2_paired']]
    assert len(rows)==18
    return dict(ranks=rows,gates=gs,prefix_pairs=9)
def lock_confirm(p):
    m='v2' if p==U else 'v1def'
    assert sha(p/'hpolish_v3.py')==H and sha(p/'graphs.json')=='2ae8d23a1509de6c1a7dc2b4d61157752be32ca396f8e4d040c293e3bb8e847b'
    rows=host(p,m);assert len(rows)==12
    if p==C:
        job=C/'v1defc1';check_run(C,job,rows,V1)
        g=gate(job/'L0_paired',C/'results/7FHI/20270111/L0')
    else:
        job,=[q.parent for q in U.glob('*/verified.json') if (q.parent/'host.json').exists()]
        check_run(U,job,rows,V2)
        g=gate(job/'gate0',U/'results/7FHI/20270111/L0')
    return dict(ranks=rows,gates=[g])
def pair_hosts():
    a=load(X/'rank_v2.json')['ranks'];b=load(X/'rank_v1def.json')['ranks']
    out=[]
    for r,t in zip(a,b,strict=True):
        key=r['target'];seed=r['seed']
        for n in ['target','seed','arm','order','tape_sha','input_sha','features']:assert r[n]==t[n],(key,seed,n)
        p,q=[z/'results'/key/str(seed)/'L0' for z in [U,C]]
        with np.load(p/'tape.npz',allow_pickle=False) as a0,np.load(q/'tape.npz',allow_pickle=False) as b0:
            assert set(a0)==set(b0) and all(eq(a0[k],b0[k]) for k in a0)
        with np.load(p/'raw.npz',allow_pickle=False) as a0,np.load(q/'raw.npz',allow_pickle=False) as b0:
            assert set(a0)==set(b0) and all(eq(a0[k],b0[k]) for k in a0 if k!='xyz')
        out.append(dict(target=key,seed=seed,tape=r['tape_sha'],order=r['order'],features=r['features']))
    return out
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='cross':table(X/'crosscard.tsv',pair_hosts());print('12 exact input/tape pairs')
    else:
        r=lock_ions() if stage=='ion' else lock_confirm({'v2':U,'v1def':C}[stage])
        put(X/('rank_'+stage+'.json'),r)
        print(stage,len(r['ranks']),len(r['gates']),sha(X/('rank_'+stage+'.json')))
