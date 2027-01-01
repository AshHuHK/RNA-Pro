"""Independent per-file verification, ranking by the untouched native summaries only."""
from cif62 import *
from scipy.spatial.transform import Rotation
def gates():
    report=[]
    for base in PRED:
        sent=[p/'sentinel_fb01'/base for p in (A,B)]
        names=['input.json','features.json','raw.npz','raw.cif','raw_conf.json','steps.json','pre_cterm.npy','tape.npz','predictions/SHA256SUMS']
        for n in names:assert (sent[0]/n).read_bytes()==(sent[1]/n).read_bytes(),(base,n)
        for gpu,src in enumerate(sent):
            host=src.parents[1];paths=[]
            for q in host.glob('gpu*/gate0/gate.json'):
                x=load(q)
                if x['weights']==WEIGHTS[base]:paths.append(q)
            path,=paths;g=load(path);fold=path.parent;glob=verify(fold)
            a,r=original(base,'fb01',20270201,src)
            assert (g['batch'],g['cycles'],g['steps'],g['dtype'],g['c_z'])==(1,10,200,'fp32',256 if base=='v2' else 128)
            assert g['math_sdpa'] and not (g['msa'] or g['rna_msa'] or g['template'] or g['tf32'])
            assert g['verified_before']==g['verified_after']==4174 and g['sha256']==WEIGHTS[base]
            assert g['seed']==20270201 and g['name']=='fb01' and g['tape_sha']==r['tape']==sha(fold/'tape.npz')
            u=load(src/'steps.json')
            assert g['native_input_sha256']==u and len(u)==200
            assert sha(src/'pre_cterm.npy')==sha(fold/'native.npy')
            for mode,vjps in [('full',200),('window',66)]:
                data=g[mode]
                assert data['input_sha256']==u and data['exact_steps']==data['updates']==200
                assert data['vjps']==vjps and data['max_diff']==0 and not any(data['max_force_grad_dx'])
                assert sha(fold/(mode+'.npy'))==sha(fold/'native.npy')
            assert (folder(base,'fb01',20270201)/'raw.cif').read_bytes()==(src/'raw.cif').read_bytes()
            report.append(dict(gpu=gpu,base=base,gate=glob['sha'],n_atoms=r['n'],steps=len(u),cross_max_A=0.,tape=r['tape'],trace=r['trace'],
                cif=r['source'],confidence=r['conf'],weights=g['weights'],tensor_count=g['verified_before'],full=200,window=66))
    if not (D/'gates.tsv').exists():table(D/'gates.tsv',report)
    put(D/'gates.json',report)
    print('Gates',len(report),stamp())
def paired(k,s):
    p,q=[folder(base,k,s) for base in PRED]
    for f in ['input.json','features.json','tape.npz']:assert (p/f).read_bytes()==(q/f).read_bytes(),(k,s,f)
    u,v=[load(f/'meta.json') for f in (p,q)]
    keys=['seed','atoms','atoms_sha','input_sha','features_sha','tape_sha','n_rna','n_protein','n_tokens','template_active','entity_poly_type','native_randn_verified']
    assert all(u[t]==v[t] for t in keys)
    assert v['native_rotations_verified']==200 and u['native_randn_verified']==401
    assert (s,k)==(u['seed'],u['name'])==(v['seed'],v['name'])
    n=u['atoms'];tape=npz(check(q/'tape.npz',u['tape_sha']))
    assert set(tape)=={'eps0','eps','translation','rotation','sample_id','schedule'}
    assert eq(tape['sample_id'],np.array([0],np.int64))
    assert tape['schedule'].shape==(201,) and np.all(np.diff(tape['schedule'])<0) and tape['schedule'][-1]==0
    assert tape['eps'].shape==(200,1,n,3) and tape['eps0'].shape==(1,n,3) and tape['translation'].shape==(200,1,1,3)
    assert all(z.dtype==np.float32 and np.isfinite(z).all() for h,z in tape.items() if h!='sample_id')
    assert eq(tape['rotation'],Rotation.random(200,random_state=np.random.RandomState(s)).as_matrix().astype('f')[:,None])
    return dict(code=k,seed=s,tape=u['tape_sha'],features=u['features_sha'],n=n,trace_v2=u['trace_sha'],trace_v1=v['trace_sha'],
                **{t:hh(val) for t,val in tape.items()})
def ranks(base):
    rows=[]
    root=PRED[base];check(root/'foldbench_inputs.json',INPUT)
    for k in cases:
        batch=[]
        for s in SEEDS:
            d=folder(base,k,s);m=load(d/'meta.json');assert (d/'SHA256SUMS').exists()
            q=d/'predictions'/(k+'_summary_confidence_sample_0.json')
            ranking=load(q)['ranking_score']
            assert math.isfinite(ranking) and ranking==m['ranking_score']==load(check(d/'raw_conf.json',m['conf_sha']))['ranking_score']
            batch.append(dict(base=base,code=k,seed=s,score=ranking,summary_sha=sha(q),cif=m['cif_sha'],tape=m['tape_sha']))
        for ix,v in enumerate(sorted(batch,key=lambda c:(-c['score'],c['seed'])),1):rows.append(dict(rank=ix,**v))
    return rows
def series():
    pairs=[paired(k,s) for k,s in itertools.product(cases,SEEDS)]
    assert len({p['schedule'] for p in pairs})==1
    assert all(len({r['tape'] for r in pairs if r['code']==k})==3 for k in cases)
    rank=sum([ranks(base) for base in PRED],[])
    assert len(pairs)==27 and len(rank)==54
    put(D/'ranks.json',rank);put(D/'tapes.json',pairs)
    if not (D/'tapes.tsv').exists():table(D/'tapes.tsv',pairs);table(D/'ranks.tsv',rank)
    print('Paired',len(pairs),'ranked',len(rank))
if __name__=='__main__':
    gates()
    if 'all' in sys.argv:series()
