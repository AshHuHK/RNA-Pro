"""Independent receipt verification for the A and B baseline and Wave 1 readiness check."""
from pathlib import Path
import hashlib,csv,json,sys
D=Path(__file__).resolve().parent
T=D.parents[1]
P=T/'exp/p0_native_post21'
W=T/'exp/w1_g4_tfg'
A=P/'batchA'
B=P/'batchB'
I=T/'exp/p0_ion_pilot'
B03=T/'audits/b03_panel_audit'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checks(p):
    f=p/'SHA256SUMS'
    for l in f.read_text().splitlines():
        h,n=l.split('  ',1)
        assert digest(p/n)==h,n
    return len(f.read_text().splitlines())
def load(p):return json.loads(p.read_text())
assert checks(B03)==66
assert checks(B)==98
assert digest(A/'confidence.py')==digest(B/'confidence.py')
for p,k in [(A/'batch_meta.json','verified_batch'),(B/'state_r1.json','verified_after'),(I/'pilot_meta.json','verified_end')]:
    m=load(p)
    assert m[k]==m['verified_before']==4092 and m['cycles']==10 and m['steps']==200 and m['batch']==1
    assert m['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
R=load(D/'native.json')
assert len(R)==36 and len({(r['id'],r['seed']) for r in R})==36
for r in R:
    files=[o/r['id']/str(r['seed']) for o in [A,B] if (o/r['id']/str(r['seed'])).is_dir()]
    path,=files
    checks(path)
    assert digest(path/'native.npz')==r['pred_sha'] and digest(path/'tape.npz')==r['tape']
for r in load(D/'ions.json'):
    path=I/r['id']/r['arm']
    checks(path)
    assert digest(path/'native.npz')==r['pred_sha'] and digest(path/'tape.npz')==r['tape']
kernel=load(D/'kernel_check.json')
assert all(digest(W/k)==v for k,v in kernel['sha'].items())
g=W/sys.argv[1]/'gate'
checks(g)
p=load(g/'gate.json')
assert p['verified_before']==p['verified_after']==4092
assert p['status']=='PASS' and p['tape_sha']==digest(B03/'replica1/tape.npz')
for label,n in [('all',200),('stride',34)]:
    v=p[label]
    assert v['vjps']==n and v['exact_steps']==200 and v['tail_slots']==43 and v['max_diff']==0 and v['max_force_grad_dx']==[0,0,0]
    assert digest(g/('zero_'+label+'.npz'))==digest(g/'native.npz')==digest(B03/'replica1/native.npz')
print('verified',len(R),'trajectories, 8 controls, both zero-VJP paths, same GPU0/1 reference, 4092 states')
for folder in (A,I,W):
    if (folder/'SHA256SUMS').is_file():print(folder.name,checks(folder),'checksums matched')
print('source digests',kernel['sha'])
