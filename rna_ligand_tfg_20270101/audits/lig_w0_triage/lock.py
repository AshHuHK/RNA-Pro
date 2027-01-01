"""No structure reference allowed in this stage. Reduce the full 96-run inventory to precommitted within-arm ranks."""
import hashlib,csv,json,os,sys,itertools,math
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1]; A=T/'exp/lig_w0_v2'; B=T/'exp/lig_w0_v1def'
I=D.parent/'lig_b43_review/w0_inputs.tsv'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
models={'v2':A,'v1def':B};arms=['L0','L0_MG2'];seeds=list(range(20270101,20270104))
weights={'v2':'8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599','v1def':'2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hsh(v):return hashlib.sha256(v).hexdigest()
def read(p):return json.loads(p.read_bytes())
def guard(root,manifest='SHA256SUMS'):
    lines=(root/manifest).read_text().splitlines()
    assert lines
    for line in lines:
        h,s=line.split('  ',1)
        p=(root/s).resolve()
        assert p.is_relative_to(root) and sha(p)==h,p
    return sha(root/manifest)
def assert_equal(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
assert sha(I)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
Q={q['id']:q for q in csv.DictReader(I.open(),delimiter='\t')}
ref_features={(v['name'],v['seed'],v['arm']):{k:t for k,t in v.items() if k.startswith('ref_') or k=='atom_to_token_idx'} for v in read(A/'verify/input_hashes.json')}
assert len(ref_features)==48
def check_gate(run,model):
    root=run.parent
    host=read(run/'host.json')
    assert host['sha256']==weights[model] and host['verified_before']==4174 and host['src_sha']==guard(root/'src')
    assert (host['batch'],host['steps'],host['cycles'],host['dtype'],host['math_sdpa'],host['tf32'])==(1,200,10,'fp32',True,False)
    assert not any(host[k] for k in ('msa','rna_msa','template'))
    sent=root/('sentinel_7eoi' if model=='v2' else 'sentinel_7eoi_v1def')
    checks=[]
    for test in ('L0_paired','L0_MG2_native','L0_MG2_paired'):
        g=run/test
        guard(g)
        t=read(g/'gate.json')
        assert t['verified_after']==t['verified_before']==4174 and t['weights']==weights[model] and t['seed']==seeds[0]
        assert t['randn_replay_calls']==401*int(test=='L0_MG2_paired')
        assert t['tape_sha']==sha(g/'tape.npz')
        native=np.load(g/'native.npy',allow_pickle=False)
        assert native.dtype==np.float32 and np.isfinite(native).all()
        assert len(t['native_input_sha256'])==len(set(t['native_input_sha256']))==200
        for mode,steps in [('full',range(200)),('window',range(94,160))]:
            z=t[mode]
            assert z['vjps']==len(steps) and z['updates']==z['exact_steps']==200 and z['max_diff']==0
            assert z['input_sha256']==t['native_input_sha256'] and z['max_force_grad_dx']==[0.,0.,0.]
            assert [v['i'] for v in z['steps']]==list(steps) and all(v['actual_rms']==v['vjp_rms']==0 for v in z['steps'])
            assert_equal(native,np.load(g/(mode+'.npy'),allow_pickle=False))
        if test.endswith('paired'):
            d=sent/t['arm']; guard(d)
            assert t['tape_sha']==sha(d/'tape.npz') and t['native_input_sha256']==read(d/'steps.json')
            with np.load(d/'raw.npz',allow_pickle=False) as out:assert_equal(out['xyz'],native)
        checks.append(dict(base=model,card=int(root==B),test=test,atoms=native.shape[1],max_diff=0.,full=200,window=66,steps=200,verified=4174,tape=t['tape_sha'],native=sha(g/'native.npy')))
    return checks
def sentinel(model):
    folder='sentinel_7eoi' if model=='v2' else 'sentinel_7eoi_v1def'
    result=[]
    for arm in arms:
        a,b=[p/folder/arm for p in [A,B]]
        guard(a);guard(b)
        hashes={}
        for f in ('raw.npz','tape.npz','features.json','input.json','raw_conf.json','steps.json'):
            hashes[f]=sha(a/f)
            assert hashes[f]==sha(b/f),f
        with np.load(a/'raw.npz',allow_pickle=False) as x, np.load(b/'raw.npz',allow_pickle=False) as y:
            for k in x.files:assert_equal(x[k],y[k])
            dx=np.max(np.abs(x['xyz']-y['xyz']))
            assert dx==0.
            result.append(dict(base=model,arm=arm,atoms=x['xyz'].shape[1],max_diff=float(dx),hashes=hashes))
    return result
def pair(model,name,seed):
    base=models[model];r=Q[name]
    p=base/'results'/name/str(seed)
    folders=[p/a for a in arms]
    tapes=[]
    with np.load(folders[0]/'tape.npz',allow_pickle=False) as x,np.load(folders[1]/'tape.npz',allow_pickle=False) as y:
        assert set(x.files)==set(y.files)=={'eps','eps0','translation','rotation','sample_id','schedule'}
        for k in x.files:
            u,v=x[k],y[k]
            assert u.dtype==(np.int64 if k=='sample_id' else np.float32) and np.isfinite(v).all()
            if k in ('eps','eps0'):
                assert np.all(np.linalg.norm(v[...,-2:,:],axis=-1)>0)
                assert u.shape[-2]+2==v.shape[-2]
                v=v[...,:-2,:]
            assert_equal(u,v)
        n=x['eps0'].shape[-2]
        assert x['eps'].shape==(200,1,n,3) and len(x['schedule'])==201
    with np.load(folders[0]/'raw.npz',allow_pickle=False) as x,np.load(folders[1]/'raw.npz',allow_pickle=False) as y:
        for k in x.files:
            if k!='xyz':assert np.array_equal(x[k],y[k][:-2])
    result=[]
    for j,folder in enumerate(folders):
        arm=arms[j];guard(folder); m=read(folder/'meta.json')
        assert (m['name'],m['seed'],m['arm'],m['ccd'],m['n_mg'],m['nucleotide_count'])==(name,seed,arm,r['ccd'],j*2,len(r['seq']))
        assert m['seq_sha']==hsh(r['seq'].encode()) and m['src_sha']==sha(base/'src/SHA256SUMS') and m['roster_sha']==sha(I)
        assert (m['updates'],m['vjps'],m['msa_rows'],m['ref_conf_type'])==(200,0,1,'rdkit') and m['weights']==weights[model]
        assert not any(m['template_active'].values()) and m['shared_prefix_tape_sha']==sha(folders[0]/'tape.npz')
        seqs=[dict(rnaSequence=dict(count=1,sequence=r['seq'])),dict(ligand=dict(count=1,ligand='CCD_'+r['ccd']))]
        if j:seqs+=[dict(ion=dict(ion='MG',count=2))]
        assert read(folder/'input.json')==[dict(name='rna_ligand',sequences=seqs)]
        for key,f in [('input','input.json'),('features','features.json'),('trace','steps.json'),('conf','raw_conf.json'),('tape','tape.npz'),('raw','raw.npz')]:
            assert sha(folder/f)==m[key+'_sha']
        feat=read(folder/'features.json')
        for k,v in ref_features[name,seed,arm].items():assert v==feat[k]['sha256'],(model,name,k)
        assert len(read(folder/'steps.json'))==len(set(read(folder/'steps.json')))==200
        c=read(folder/'raw_conf.json')
        assert math.isfinite(c['ranking_score']) and c['ranking_score']==c['summary_confidence']['ranking_score']
        with np.load(folder/'raw.npz',allow_pickle=False) as raw:
            assert raw['xyz'].dtype==np.float32 and raw['xyz'].shape==(1,n+j*2,3) and np.isfinite(raw['xyz']).all()
            assert set(m['atoms_sha'])==set(raw.files)-{'xyz'}
            assert all(hsh(raw[k].tobytes())==v for k,v in m['atoms_sha'].items())
            assert np.array_equal(c['atom_to_token_idx'],raw['token'])
            assert m['atom_order_sha']==hsh(json.dumps(m['atoms_sha'],sort_keys=True).encode())
        result.append(dict(id=f'{model}_{name}_{seed}_{arm}',base=model,target=name,arm=arm,seed=seed,ranking_score=c['ranking_score'],plddt=c['plddt'],
                           atoms=n+j*2,atom_order_sha=m['atom_order_sha'],ref_pos=feat['ref_pos']['sha256'],ref_mask=feat['ref_mask']['sha256'],
                           **{k:m[k] for k in ('raw_sha','trace_sha','conf_sha','tape_sha','input_sha','features_sha')}))
    return result
def write(file,x):
    with (D/file).open('x') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
def jobs(base):
    for q in sorted(base.iterdir()):
        if q.is_dir() and (q/'verified.json').is_file() and (q/'host.json').is_file():
            model=next(k for k,h in weights.items() if h==read(q/'host.json')['sha256'])
            yield q,model
def lock():
    assert not (D/'SHA256SUMS').exists() and not (D/'ranking.json').exists()
    pins={k:guard(d) for k,d in models.items()}
    pins['methods']=guard(D,'methods.sha256')
    gates=[]; cross=[];rows=[]
    for base in (A,B):
        runs=list(jobs(base))
        assert len(runs)==2 and {m for q,m in runs}==set(models)
        for q,model in runs:
            guard(q)
            log=read(q/'verified.json')
            assert log['verified_after']==4174 and len(log['inventory'])==(48 if models[model]==base else 2)
            gates+=check_gate(q,model)
    for model in models:cross+=sentinel(model)
    for name,seed in itertools.product(Q,seeds):
        x,y=[pair(m,name,seed) for m in models]
        for a,b in zip(x,y):
            for k in ('tape_sha','atom_order_sha','input_sha','ref_pos','ref_mask'):assert a[k]==b[k]
        rows.extend(x+y)
    assert len(rows)==len({r['id'] for r in rows})==96
    for key in itertools.product(models,Q,arms):
        c=[r for r in rows if (r['base'],r['target'],r['arm'])==key]
        assert len(c)==3
        for j,r in enumerate(sorted(c,key=lambda v:(-v['ranking_score'],v['seed'])),1):r['rank']=j
    write('pairing.json',dict(pins=pins,zero_vjp=gates,crosscard=cross))
    write('ranking.json',rows)
    with (D/'ranking.sha256').open('x') as f:
        for k in ['ranking.json','pairing.json','methods.sha256']:print(sha(D/k),k,sep='  ',file=f)
    print('LOCK',len(rows),'raw,',len(gates),'zero gates,',len(cross),'crosscard,',sha(D/'ranking.sha256'))
if __name__=='__main__':
    if sys.argv[1:]==['--lock']:lock()
    elif sys.argv[1:]==['--test']:
        print('gates',len(check_gate(A/'v2r1','v2')),'pair',len(pair('v2','7EOI',seeds[0])))
    elif sys.argv[1:] in (['--v2'],['--v1def']):
        m=sys.argv[1][2:]; print(m,'cross-card',sentinel(m))
    else:raise SystemExit('specify stage')
