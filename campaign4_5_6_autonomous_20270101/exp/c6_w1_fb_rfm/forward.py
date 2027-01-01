"""Blind CPU models. Only anonymous sequences, pinned package and model weights enter here."""
from pathlib import Path
import sys,os,hashlib,json,base64
D=Path(__file__).resolve().parent;T=D.parents[1];W=D.parent/'lig_w1_rfm_pure21'
P=D/'blind';F=W/'frozen';I=D/'foldbench_inputs.json'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (D/'SHA256SUMS').exists()
def audit(ev,a):
    if ev!='open' or not isinstance(a[0],(str,bytes)):return
    q=Path(os.path.abspath(os.fsdecode(a[0])))
    if q.suffix.lower() in ('.pdb','.cif','.mmcif','.ent','.parquet'):raise PermissionError(q)
    if not q.is_relative_to(T):return
    if q.is_relative_to(P) or q.is_relative_to(D/'runtime') or q.is_relative_to(W/'src') or q.is_relative_to(W/'decisions'):return
    if q in (F/'model.pt',F/'criteria.json',F/'SHA256SUMS',I,D/'engine.sha256',D/'blind.py',D/'forward.py'):return
    raise PermissionError(q)
sys.addaudithook(audit)
sys.path[:0]=[str(W/'src'),str(W/'decisions')]
from offline import deny_network
inputs=json.loads(I.read_bytes())
assert hashlib.sha256(I.read_bytes()).hexdigest()+'  foldbench_inputs.json' in (D/'engine.sha256').read_text().splitlines()
assert [r['name'] for r in inputs]==['fb%02d'%i for i in range(1,10)]
def check_stop():
    if any((T/q).exists() for q in ('STOP','PAUSE')):raise SystemExit(3)
def write_once(p,items):
    with p.open('x') as f:json.dump(items,f,sort_keys=True)
if sys.argv[1]=='thermo':
    from thermo import RNA,prepare
    P.mkdir()
    for r in inputs:
        check_stop()
        s=r['sequences'][0]['rnaSequence']['sequence'];nm=r['name']
        t=prepare([s]);assert t==prepare([s])
        def mfe():
            md=RNA.md();md.temperature=37.;md.dangles=2;md.noLP=0
            fc=RNA.fold_compound(s,md);ss,e=fc.mfe()
            return [[i,j,'cWW'] for i,j in enumerate(RNA.ptable(ss)) if i and j>i],ss,e
        z=mfe();assert z==mfe()
        row=dict(id=nm,sha=hashlib.sha256(t).hexdigest(),data=base64.b64encode(t).decode(),mfe=z[0],ss=z[1],energy=z[2],version=RNA.__version__)
        write_once(P/(nm+'_vienna.json'),row);print(nm,len(s),len(z[0]),row['version'])
else:
    assert sys.argv[1]=='rfm'
    from predict import run_once
    from network import load,sha,verify,LW,REV,Pure,phys,torch,np
    deny_network();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    c=load(F/'criteria.json')
    assert sha(F/'criteria.json')=='9f8bb9f5659fea2892617ddf5b1395446053601a4bc2d44a8cdf5b77a30dfd75'
    assert sha(F/'model.pt')==c['model_sha']=='13293c21df1a75283af294d6418885ca1563ca6d30410aa51fbd1bcd97d38f2a'
    assert verify(W/'src')==c['src'] and verify(W/'decisions')==c['decisions']
    assert c['classes']==LW and c['reverse']==REV and c['tag']=='seq_18'
    net=Pure().eval();net.load_state_dict(torch.load(F/'model.pt',weights_only=True,map_location='cpu'),strict=True)
    t=c['thresholds'];th=np.array([t['cww']]+[t['nc17']]*17,dtype=np.float32)
    print(c['tag'],c['model_sha'],t,sha(I))
    for r in inputs:
        check_stop()
        nm=r['name'];s=r['sequences'][0]['rnaSequence']['sequence'];n=len(s)
        row=dict(id=nm,seq=[s]);b=load(P/(nm+'_vienna.json'));assert b['id']==nm and b['version']=='2.7.2'
        v=phys(b).numpy();assert v.shape==(n,n)
        bp=torch.zeros(n,n)
        p=run_once(net,False,row,bp)
        assert np.array_equal(p,run_once(net,False,dict(id='anon',seq=[s]),bp))
        path=P/(nm+'.npz');assert not path.exists()
        np.savez(path,cww=p[:,:,0],lw18=p,nc17=p[:,:,1:],classes=np.asarray(LW,dtype='U3'),reverse=np.array(REV,dtype='<i2'),
                seq_sha=hashlib.sha256(s.encode()).hexdigest(),thresholds=th,model_sha=c['model_sha'])
        calls=[[int(i+1),int(j+1),LW[k],float(p[i,j,k])] for i,j,k in zip(*np.nonzero((p>=th)&np.triu(np.ones((n,n),bool),1)[...,None]))]
        bpp=[[int(i+1),int(j+1),'cWW'] for i,j in zip(*np.nonzero(np.triu(v>.5,1)))]
        write_once(P/(nm+'_calls.json'),dict(rfm=calls,bpp=bpp,mfe=b['mfe'],sha=sha(path)))
        print(nm,n,sum(z[2]=='cWW' for z in calls),sum(z[2]!='cWW' for z in calls),len(bpp))
