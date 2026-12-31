"""Validate every input against an independent grid and phase 0. Only measured coordinates reach measure()."""
from measure import *
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
PINS={AD/'src':'033a9e5e6d6d7fbf39f540fa1f9adedb926a450eaa1e1fb24c1adb4539cfeb17',
      P0/'batchA':'e5979f08eae024a3c8da0c463db1b6b5b70a45b9fe07c36f288b2a5c4734d0a5',
      P0/'batchB':'865f1ed08bc9aec432d4d7d5d42487f88866da438bc0a6528c455bef223f6420',
      B3:'50f35215cbb7c6d248965e784be16cdda9f1306f75fd9f806e44b2b57f6176b4',
      B6:'a15748ded755ae00bd9368501395f92d76468220cb2eb15fb02d7907ecd3b46e'}
def checked(folder,filename='SHA256SUMS'):
    out={}
    for l in (folder/filename).read_text().splitlines():
        h,p=l.split('  ',1)
        assert p not in out and len(h)==64 and sha(folder/p)==h,(folder,p)
        out[p]=h
    assert out
    return out
def locks():
    for path,pin in PINS.items():
        assert sha(path/'SHA256SUMS')==pin,path
        checked(path)
    checked(B6,'validation_tools.sha256');checked(B9,'prereg.sha256')
    checked(BD,'locked.sha256')
def gate(job,final=True):
    f=job/'gate'
    checked(f)
    m=load(f/'gate.json')
    assert m['status']=='PASS' and m['model']=='protenix_base_default_v0.5.0'
    assert m['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
    assert m['cycles']==10 and m['steps']==200 and m['verified_before']==m['verified_after']==4092
    for label,n in [('all',200),('stride',34)]:
        info=m[label]
        assert info['vjps']==n and info['exact_steps']==200 and info['max_diff']==0 and info['tail_slots']==43
        assert info['max_force_grad_dx']==[0,0,0]
        eqnp(f/('zero_'+label+'.npz'),f/'native.npz',True)
    eqnp(f/'native.npz',p0('7Q48',SEEDS[0])/'native.npz',True)
    if final:
        checked(job)
        assert load(job/'verified.json')['verified_after']==4092
def jobs():
    s=SEEDS[0]
    for k in G6:
        yield ('pilot',k,s,'Native',0.,p0(k,s))
        grid=[(REPAIR,0.)]
        if k in G5:grid+=[(a,b) for a in [A1,A2,J1,J2] for b in (.14,.25)]
        if k in PILOT:grid.append((NS,.25))
        if k in ('8TNS','8Q4O'):grid.append((AT,.25))
        for a,b in grid:
            root=BD/'decoys' if a in (J1,J2) else AD/'results'
            yield ('pilot',k,s,a,b,root/k/str(s)/f'{a}_b{round(100*b):02d}')
    for k in G5:
        for s in (SEEDS if k in ('7Q48','7SXP') else SEEDS[:1]):
            for a in ('RNA','K2','LI2'):
                yield ('ion',k,s,a,0.,IM/k/str(s)/a)
@lru_cache(None)
def ref(k,s):
    f=p0(k,s)
    check=checked(f)
    n=mask_check(f/'tape.npz')
    with np.load(f/'native.npz') as x:
        assert n==len(frozen.atoms(x,0,IDX[k]['seq']))
    return f,check
def check_input(parent,k,arm):
    seq=[dict(rnaSequence=dict(sequence=IDX[k]['seq'],count=1))]
    if arm in ('K2','LI2'):seq.append(dict(ion=dict(ion=arm[:-1],count=2)))
    assert load(parent/'input.json')==[dict(name=k,sequences=seq)],parent
def check_times(tape,logs):
    with np.load(tape) as f:
        sig=f['schedule']
        ts=sig[:-1]*np.where(sig[1:]>1.,np.float32(1.8),np.float32(1.))
    expected=[float(t) for i,t in enumerate(ts) if not i%2 and 2.5<=t<=165]
    assert len(logs)==len(expected)==34 and [r['t'] for r in logs]==expected
def check_force(f,base,arm,b,k,m):
    logs=load(f/'forces.json')
    check_times(base/'tape.npz',logs)
    if arm==AT:
        assert 'rings' not in m and 'stems' not in m and 'hint_source' not in m
        with np.load(base/'native.npz') as v:
            seq=IDX[k]['seq']
            pairs=frozen.cww(frozen.atoms(v,0,seq),seq,range(len(seq)))
        assert m['native_pairs']==pairs and len(pairs)>0
        assert all(r['pairs']==pairs and set(r['terms'])=={'anti'} for r in logs)
    else:
        assert m['hint_source']==sha(HINT)
        graph=GRAPH[k]
        assert graph[arm if arm in (J1,J2) else 'Q']==m['rings'] and graph['stems']==m['stems']
        for step in logs:
            assert step['edges']==4*len(m['rings']) and step['virtual_k'] is False
            assert step['no_stack_dist']==(arm==NS)
            assert step['arm']=={A1:'Arm1',NS:A2}.get(arm,arm)
    assert all(v['budget']==[float(np.float32(b))] for v in logs)
    return dict(masked_planes=sum(r.get('plane_masked',0) for r in logs),planes=sum(r.get('planes',0) for r in logs),
                masked_axes=sum(r.get('axis_masked',0) for r in logs),masked_bases=sum(r.get('base_masked',0) for r in logs),
                zero_radius=sum(r.get('o6_zero_radius',0) for r in logs),
                min_norm=min(r['safe_norm'][0] for r in logs),max_norm=max(r['safe_norm'][0] for r in logs))
def check_job(job):
    ph,k,s,arm,b,f=job
    base,ns=ref(k,s)
    if arm=='Native':return dict(tape_sha=ns['tape.npz']),{}
    hashes=checked(f)
    m=load(f/'meta.json')
    assert [m['arm'],m['name'],m['seed'],m['budget']]==[arm,k,s,b]
    assert m['batch']==base.parent.parent.name
    guided=b!=0.
    assert m['tail_slots']==43 and m['vjps']==(34 if guided else 0)
    tail=load(f/'tail.json')
    assert [z['i'] for z in tail]==list(range(157,200))
    extra=dict(n_rejected=sum(z['rejected'][0] for z in tail),vjps=m['vjps'],tail_slots=43,
               max_f=m['max_force_grad_dx'][0],max_grad=m['max_force_grad_dx'][1],max_dx=m['max_force_grad_dx'][2])
    if not guided:
        assert m['max_force_grad_dx']==[0,0,0] and 'forces.json' not in hashes
        assert not {'rings','stems','hint_source','native_pairs'}.intersection(m)
    else:
        assert min(m['max_force_grad_dx'])>0
        extra.update(check_force(f,base,arm,b,k,m))
    if ph=='pilot':
        check_input(f.parent,k,arm)
        assert m['tape_sha']==ns['tape.npz'] and m['sha_native']==ns['native.npz']
        if not guided:eqnp(f/'raw.npz',base/'native.npz',True)
    else:
        check_input(f,k,arm)
        n=2 if arm!='RNA' else 0
        assert hashes['tape.npz']==m['tape_sha']
        mask_check(f/'tape.npz',base/'tape.npz',n)
        if not n:
            eqnp(f/'raw.npz',base/'native.npz',True)
            if s==SEEDS[0]:
                for stage in STAGES:eqnp(f/(stage+'.npz'),AD/'results'/k/str(s)/'Arm_RepairOnly_b00'/(stage+'.npz'),True)
        else:
            assert m['rna_tape_sha']==ns['tape.npz']
            if arm=='LI2':eqnp(f/'tape.npz',f.parent/'K2/tape.npz',True)
            if k in ('7Q48','7SXP') and s==SEEDS[0]:
                prior=ION/k/arm
                checked(prior)
                eqnp(f/'tape.npz',prior/'tape.npz',True)
                eqnp(f/'raw.npz',prior/'native.npz',True)
                eqnp(f/'raw_ions.npz',prior/'ions.npz')
    return m,extra
def score_job(job):
    ph,k,s,arm,b,f=job
    m,extra=check_job(job)
    rows=[]
    for st in (('raw',) if arm=='Native' else STAGES):
        r=measure(k,s,arm,b,st,f,m,ph)
        r.update(extra)
        if arm==AT:
            r['trap_pairs']=m['native_pairs']
            r['surviving_trap']=sorted(set(map(tuple,r['cww_pred']))&set(map(tuple,m['native_pairs'])))
        rows.append(r)
    return rows
def test_current(grid):
    locks()
    gate(AD/'run1',False)
    js=[j for j in jobs() if (j[-1]/'SHA256SUMS').exists() and grid in str(j[-1])]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for rs in pool.map(score_job,js):
            for r in rs:
                print(r['id'],r['seed'],r['arm'],r['budget'],r['stage'],r['hits'],r['valid'],r['lt20'],r['outliers'],r['safe7'],round(r['rms_core_AA'],3))
if __name__=='__main__':test_current(sys.argv[1])
