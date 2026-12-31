import sys, hashlib, json, csv
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
o=d/'trial1'
m=json.loads((o/'metrics.json').read_text())
assert m['status']=='PASS' and m['verified_before']==m['verified_after']
assert m['exact_steps']==m['vjps']==m['steps']==200 and m['exact_final']
assert m['max_diff']==0 and m['max_step_input_diff']==0 and m['max_force_grad_dx']==[0,0,0]
assert hashlib.sha256((o/'tape.npz').read_bytes()).hexdigest()==m['tape_sha']
with np.load(o/'tape.npz') as t:
    assert all(np.isfinite(val).all() for val in t.values())
    s=t['schedule']
    th=s[:-1]*np.where(s[1:]>1,np.float32(1.8),np.float32(1.))
    selected=(th>=2.5)&(th<=165)&(np.arange(len(th))%2==0)
    print('stride2 VJP steps',sum(selected),'tail',sum(th<2.5))
    approx=m['native_s']+(m['zero_s']-m['native_s'])*sum(selected)/200
    print('single guided diffusion no force/polish overhead estimate_s',approx,'4 arms',m['native_s']+3*approx)
a,b = [np.load(o/f'{x}.npz',allow_pickle=False) for x in ('native','zero')]
assert a['xyz'].dtype == np.float32 and a['xyz'].tobytes()==b['xyz'].tobytes()
x=a['xyz'][0]
token=a['token']
names=a['atom_name']
assert all(n[0] not in 'HD' for n in names)
u,v=np.where(np.triu(np.linalg.norm(x[:,None]-x[None],axis=-1)<2,1))
link=[]
counts=np.zeros((2,2),int)
for i,j in zip(u,v):
    gap=token[j]-token[i]
    if gap==0:continue
    if gap==1 and (names[i],names[j])==("O3'",'P'):
        link.append((i,j))
        continue
    dist=np.linalg.norm(x[i]-x[j])
    print('short',token[i],names[i],token[j],names[j],dist)
    counts[int(gap>1)] += [int(dist<1.5),1]
print('adjacent',counts[0],'nonadjacent',counts[1],'all',counts.sum(0))
assert counts.sum(0).tolist()==[m['native_geometry'][0][k] for k in ['clash_lt15','clash_lt20']]
assert len(link)==len(set(token))-1
with (d/'coverage.tsv').open() as f:
    r=list(csv.DictReader(f,delimiter='\t'))
print('rows',len(r),'pair',sum(int(t['OOF_pair_files']) for t in r),'nonempty',sum(int(t['frozen_count'])>0 for t in r),'joint',sum(int(t['joint']) for t in r))
print('first directed',sum(int(t['first_directed_edges']) for t in r),'excluded',sum(int(t['lt4_in_first']) for t in r),'rows affected',sum(int(t['lt4_in_first'])>0 for t in r))
