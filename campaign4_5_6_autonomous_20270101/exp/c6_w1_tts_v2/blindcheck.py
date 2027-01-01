"""Read-only protocol validation. Predicted coordinates and native scores only."""
from pathlib import Path
import numpy as np
import os,hashlib,sys,math,json,csv,itertools,collections
D=Path(__file__).resolve().parent
T=D.parents[1]
L=D.parent/'lig_w0_v2'
EXPECTED={'S0':(1.5,.8,1.003),'S1':(1.,.8,1.003),'S2':(1.,1.,1.05)}
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with (D/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with (D/p).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def read(p):return json.loads((D/p).read_bytes())
def table(p,items):
    with (D/p).open('x') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys(),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(items)
def verify(p):
    p=D/p;entries={}
    for line in p.read_text().splitlines():
        h,name=line.split('  ',1);path=p.parent/name
        assert name not in entries and len(h)==64 and sha(path)==h,path
        entries[name]=h
    return entries
def lock(p,paths):
    assert not (D/p).exists()
    with (D/p).open('x') as f:
        for path in sorted(set(paths)):
            print(sha(path),str((D/path).relative_to(D)),file=f,sep='  ')
    verify(p)
    print(p,sha(p))
def guard():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert not any((T/k).exists() for k in ('STOP','PAUSE'))
def roster():
    f=T/'audits/lig_b43_review/w0_inputs.tsv'
    assert sha(f)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
    return {r['id']:r for r in rows(f)}
def grid():
    return itertools.product(EXPECTED,sorted(roster()),range(20270101,20270106))
def fingerprint(z):
    return [(k,str(z[k].dtype),tuple(z[k].shape),digest(z[k].tobytes())) for k in sorted(z.files)]
def audit():
    guard()
    protocol=sha('protocol.lock')
    verify('protocol.lock');verify('source.sha256')
    profiles=[p for p in (D/'inference').glob('*/verified.json')]
    assert len(profiles)==1
    stage=profiles[0].parent;summary=read(profiles[0]);assert summary['verified_after']==4174
    gate=D/'gate'/stage.name;verify(gate/'SHA256SUMS');verify(gate/'S0/SHA256SUMS')
    status=read(gate/'gate0.json')
    assert status['max_diff']==0. and status['confidence_identical'] and status['equal_steps']==200
    zero=read(gate/'S0/gate.json')
    for name,n in [('full',200),('window',66)]:
        z=zero[name]
        assert z['max_diff']==0. and z['exact_steps']==200 and z['vjps']==n and z['max_force_grad_dx']==[0.,0.,0.]
    for arm in ('S1','S2'):
        q=read(gate/(arm+'.json'))
        assert q['native_steps']==200 and q['finite'] and q['max_diff']==0.
    k=roster();assert len(k)==8
    jobs={(r['arm'],r['name'],r['seed']):r for r in summary['inventory']}
    assert len(jobs)==len(summary['inventory'])==120 and set(jobs)==set(grid())
    iv=L/'v2r1/verified.json'
    assert sha(iv)=='81723a087f3e399dcd67aecc74b60acd2ee06ac0f8d1f4143f08e87299a31ef7'
    src={(q['name'],q['seed']):q for q in read(iv)['inventory'] if q['arm']=='L0'}
    pairs={};samples=[];shape=[];used=0
    for a,n,s in grid():
        guard()
        path=D/'raw'/a/n/str(s);j=jobs[a,n,s]
        assert j['path']==str(path.relative_to(D)) and sha(path/'SHA256SUMS')==j['sha']
        fields=verify(path/'SHA256SUMS')
        assert len(fields)==7
        m=read(path/'meta.json')
        assert (a,n,s)==(m['arm'],m['name'],m['seed'])
        assert m['protocol']==protocol and m['n_mg']==0 and m['msa_rows']==1 and not any(m['template_active'].values())
        assert m['config']==dict(zip(('eta','gamma','noise'),EXPECTED[a]))
        assert m['weights']=='8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'
        assert (m['updates'],m['vjps'])==(200,0)
        assert m['ccd']==k[n]['ccd'] and m['seq_sha']==digest(k[n]['seq'].encode())
        assert m['reused']==(a=='S0' and s<=20270103)
        if m['reused']:
            old=L/'results'/n/str(s)/'L0'
            assert sha(old/'SHA256SUMS')==src[n,s]['sha']
            assert all(sha(old/key)==h for key,h in fields.items() if key!='meta.json')
            used+=1
        for h,f in [('tape','tape.npz'),('features','features.json'),('input','input.json'),('raw','raw.npz'),('conf','raw_conf.json'),('trace','steps.json')]:
            assert fields[f]==m[h+'_sha']
        assert len(read(path/'steps.json'))==200
        with np.load(path/'tape.npz',allow_pickle=False) as z:
            fp=fingerprint(z)
            for key,dtype,ss,h in fp:
                assert m['tape_arrays'][key]==dict(sha256=h,dtype='torch.'+dtype,shape=list(ss))
                shape.append(dict(arm=a,target=n,seed=s,key=key,dtype=dtype,shape=','.join(map(str,ss)),digest=h))
            assert len(fp)==6 and all(np.isfinite(z[t]).all() for t in z.files)
            assert all(z[t].dtype==np.float32 for t in z.files if t!='sample_id')
        with np.load(path/'raw.npz',allow_pickle=False) as z:
            assert z['xyz'].shape==(1,m['atoms'],3) and z['xyz'].dtype==np.float32 and np.isfinite(z['xyz']).all()
            ft={b:digest(z[b].tobytes()) for b in z.files if b!='xyz'}
            assert ft==m['atoms_sha']
        same=(m['input_sha'],m['features_sha'],m['tape_sha'],ft,fp)
        assert pairs.setdefault((n,s),same)==same
        conf=read(path/'raw_conf.json')
        assert math.isfinite(conf['ranking_score'])
        samples.append(dict(arm=a,target=n,seed=s,reused=int(m['reused']),n=m['atoms'],input_sha=m['input_sha'],
                        features_sha=m['features_sha'],tape_sha=m['tape_sha'],trace_sha=m['trace_sha'],raw_sha=m['raw_sha'],
                        conf_sha=m['conf_sha'],ranking_score=conf['ranking_score'],seconds=m['elapsed_s']))
    assert len(shape)==720 and len(pairs)==40 and used==24
    print('paired',len(pairs),'arrays',len(shape),'reused',used,'new',len(samples)-used)
    return samples,shape

def only_raw():
    samples,tapes=audit()
    table('raw_audit.tsv',samples);table('array_audit.tsv',tapes)
    lock('raw.lock',[D/q for q in ('protocol.lock','raw_audit.tsv','array_audit.tsv','blindcheck.py')]+
       [v for k in ('raw','inference','gate') for v in (D/k).rglob('*') if v.is_file()])
def choices():
    guard();verify('raw.lock');verify('polish.lock')
    c=rows('polish/choice.tsv')
    record={(r['arm'],r['target'],int(r['seed'])):r for r in c}
    assert len(c)==len(record)==120 and set(record)==set(grid())
    paths=[D/z for z in ('raw.lock','polish.lock','polish/choice.tsv','protocol.lock','evaluation.lock')]
    for a,n,s in grid():
        r=record[a,n,s];d=D/'polish'/a/n/str(s);b=D/'raw'/a/n/str(s)
        verify(d/'SHA256SUMS')
        assert r['path']==str((d/'with_rollback.npz').relative_to(D))
        assert r['raw_sha']==sha(b/'raw.npz') and r['conf_sha']==sha(b/'raw_conf.json')
        assert r['output_sha']==sha(d/'with_rollback.npz') and r['receipt_sha']==sha(d/'receipt.json')
        assert float(r['ranking_score'])==read(b/'raw_conf.json')['ranking_score']
        z=read(d/'safety.json')['metrics']
        assert int(r['safe'])==int(z['geometry_full'] and z['pb_pass'] and z['stereo_ok']) and z['pb_n']==22
        paths.extend([q for q in d.iterdir() if q.is_file()]+[b/'raw.npz',b/'raw_conf.json'])
        with np.load(b/'raw.npz',allow_pickle=False) as u,np.load(d/'with_rollback.npz',allow_pickle=False) as x:
            assert set(u.files)==set(x.files)
            assert all(x[k].dtype==u[k].dtype and x[k].shape==u[k].shape and x[k].tobytes()==u[k].tobytes() for k in u.files if k!='xyz')
            assert x['xyz'].dtype==np.float32 and x['xyz'].shape==u['xyz'].shape and np.isfinite(x['xyz']).all()
    for a,n in itertools.product(EXPECTED,roster()):
        five=sorted((record[a,n,s] for s in range(20270101,20270106)),key=lambda q:(-float(q['ranking_score']),int(q['seed'])))
        safe=next((v for v in five if int(v['safe'])),None)
        for i,v in enumerate(five):
            assert int(v['rank'])==i+1 and int(v['native_top'])==(i==0) and int(v['safe_top'])==(v is safe)
    print('raw and polished arrays plus blind choices validated',len(c))
    return paths
if __name__=='__main__':
    guard()
    if sys.argv[1]=='verify':
        audit();choices();verify('choice.lock')
    else:
        assert not (D/'SHA256SUMS').exists()
        if sys.argv[1]=='raw':only_raw()
        elif sys.argv[1]=='select':
            assert not (D/'choice.lock').exists()
            verify('evaluation.lock')
            lock('choice.lock',choices())
        else:raise ValueError(sys.argv[1])

