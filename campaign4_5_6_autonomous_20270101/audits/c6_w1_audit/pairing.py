"""Independent audit of literal sampling parameter edits, anonymous input, stored traces and every noise tensor."""
from common import *
import ast
lock='5a326bf966bf7c7bfcec0d4a20fc13ba602727ae4a06e5a1c265936bf78b2ce4'
weights='8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'
assert sha(A/'protocol.lock')==lock
cfg={'S0':dict(eta=1.5,gamma=.8,noise=1.003),'S1':dict(eta=1.,gamma=.8,noise=1.003),'S2':dict(eta=1.,gamma=1.,noise=1.05)}
roster=U/'lig_b43_review/w0_inputs.tsv'
Q={x['id']:x for x in read(check(roster,'c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'))}
def hb(b):return hashlib.sha256(b).hexdigest()
def static():
    for t in ('protocol.lock','source.sha256'):
        for line in (A/t).read_text().splitlines():
            h,path=line.split('  ',1);check(A/path,h)
    verify(F/'src','201c3f08dbd2b00394632f0b3ac8c7780d726ea0ddef1720b25a567fb0004fd6')
    host=(F/'src/host_v2.py').read_text().replace('gpu1.sh','gpu0.sh').replace("CUDA_VISIBLE_DEVICES='1'","CUDA_VISIBLE_DEVICES='0'")
    assert host==(A/'src/host_v2.py').read_text()
    orig=(F/'src/loop_c.py').read_text()
    for old,new in [('eff_amp=.12):','eff_amp=.12, eta=1.5, gamma=.8, noise=1.003):'),('1.8 if levels','1.+gamma if levels'),('1.003 * (th','noise * (th'),('core.stock_step(x,predict(x),th,nxt)','x + eta * (nxt - th) * ((x - predict(x)) / th)')]:
        assert orig.count(old)==1
        orig=orig.replace(old,new)
    assert orig==(A/'src/loop_c.py').read_text() and sha(A/'src/confidence.py')==sha(F/'src/confidence.py')
    tree=ast.parse((A/'src/run.py').read_text())
    calls=[ast.unparse(v) for v in ast.walk(tree) if isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id=='replay']
    assert 'replay(kw, tape, trace=trace, **CFG[arm])' in calls
    g=A/'gate/a1';sig=verify(g);verify(g/'S0')
    q=load(g/'S0/gate.json');base=W/'results/7EOI/20270101/L0'
    verify(base)
    assert q['name']=='7EOI' and q['seed']==20270101 and q['protocol']==lock and q['weights']==weights
    assert q['dtype']=='fp32' and not any(q[n] for n in ('msa','rna_msa','template','tf32')) and q['math_sdpa']
    assert q['verified_after']==q['verified_before']==4174
    x=arr(base/'raw.npz')['xyz'];deltas=[]
    for version in ('native','full','window'):
        y=np.load(g/'S0'/(version+'.npy'),allow_pickle=False)
        assert eq(x,y)
        deltas.append(float(abs(x-y).max()))
    steps=load(base/'steps.json')
    assert len(steps)==200 and steps==q['native_input_sha256']==q['full']['input_sha256']==q['window']['input_sha256']
    assert sha(g/'S0/tape.npz')==sha(base/'tape.npz')==q['tape_sha']
    assert load(g/'sentinel.json')==dict(config=cfg,passed=True,protocol=lock)
    for a in AA[1:]:
        v=load(g/(a+'.json'));assert v['finite'] and v['native_steps']==200 and v['max_diff']==0.
    return dict(gate=sig,cfg=cfg,lock=lock,weights=weights,host_equal_after_device_swap=True,conf_head_equal=True,loop_edits_exact=True,call_sites=calls,max_diff=deltas,native_trace=sha(base/'steps.json'),steps=200,gate0=load(g/'gate0.json'))
def run(ks):
    stop();k,s=ks;tags={};ref=None;g=Q[k];seq=g['seq']
    for a in AA:
        j=(a,k,s);p=src(*j);mh=verify(p)['sha'];m=load(p/'meta.json')
        assert (m['arm'],m['name'],m['seed'])==j and m['config']==cfg[a] and m['protocol']==lock
        assert m['model']=='protenix-v2' and m['weights']==weights and m['src_sha']==sha(A/'src/SHA256SUMS')
        assert not any(m['template_active'].values()) and m['msa_rows']==1 and m['n_mg']==0 and m['updates']==200 and m['vjps']==0
        assert m['seq_sha']==hb(seq.encode()) and m['ccd']==g['ccd'] and m['roster_sha']==sha(roster)
        assert m['reused']==(a=='S0' and s<=20270103)
        for key,f in dict(raw='raw.npz',input='input.json',conf='raw_conf.json',features='features.json',trace='steps.json',tape='tape.npz').items():
            check(p/f,m[key+'_sha'])
        assert load(p/'input.json')==[dict(name='rna_ligand',sequences=[dict(rnaSequence=dict(count=1,sequence=seq)),dict(ligand=dict(count=1,ligand='CCD_'+g['ccd']))])]
        assert len(load(p/'steps.json'))==200
        x=arr(p/'raw.npz');assert x['xyz'].dtype==np.float32 and np.isfinite(x['xyz']).all()
        assert m['atoms_sha']=={t:hb(v.tobytes()) for t,v in x.items() if t!='xyz'}
        tape=arr(p/'tape.npz');assert set(tape)=={'schedule','eps','eps0','translation','rotation','sample_id'}
        assert {t:dict(sha256=hb(v.tobytes()),shape=list(v.shape),dtype='torch.'+str(v.dtype)) for t,v in tape.items()}==m['tape_arrays']
        assert all(np.isfinite(v).all() for v in tape.values())
        if ref is None:ref=(m,tape)
        else:
            r,z=ref
            assert all(eq(v,z[t]) for t,v in tape.items())
            assert all(m[f]==r[f] for f in ['input_sha','features_sha','atoms_sha','tape_sha','tape_arrays','ccd_sha','ref_conf_id','atom_order_sha'])
        if m['reused']:
            old=W/'results'/k/str(s)/'L0';assert verify(old)['sha']==m['original_manifest']
            for f in ['input.json','raw.npz','features.json','tape.npz','steps.json','raw_conf.json']:assert sha(old/f)==sha(p/f)
        tags[a]=dict(score=load(p/'raw_conf.json')['ranking_score'],mh=mh,trace=m['trace_sha'],raw=m['raw_sha'],tape=m['tape_sha'])
    return dict(id=k,seed=s,arms=tags,paired=True,array_count=6,n_steps=200,matched_old=s<=20270103,features=m['features_sha'],input=m['input_sha'],tape_sha=m['tape_sha'],eps=m['tape_arrays']['eps']['sha256'])
if __name__=='__main__':
    q=static();put(D/'sentinel.json',q);print('GATE',q['max_diff'],q['steps'])
    pairs=list(itertools.product(KG,SD));done=[]
    while pairs:
        stop();ready=[u for u in pairs if all((src(a,*u)/'SHA256SUMS').is_file() for a in AA)]
        if not ready:time.sleep(6);continue
        for u in ready:
            row=run(u);pairs.remove(u);done.append(row);print(stamp(),*u,len(done))
    assert len(done)==40 and sum(x['matched_old'] for x in done)==24
    assert all(len({v['eps'] for v in done if v['id']==k})==5 for k in KG)
    done.sort(key=lambda v:(v['id'],v['seed']))
    put(D/'tapes.json',done);tab(D/'tapes.tsv',done)
