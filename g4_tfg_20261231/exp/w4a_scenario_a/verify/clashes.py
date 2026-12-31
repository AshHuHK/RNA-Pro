"""Enumerate residual endpoint clashes in the predictions, with one-based RNA positions."""
import os,csv,sys,json
from pathlib import Path
import numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
here=Path(__file__).resolve().parent
wave=here.parent
def read(f):return json.loads(f.read_bytes())
records=[]
for u in read(wave/'unique_sets.json')['entries']:
    for arm in ('C','T'):
        d=wave/'results'/u['id']/str(u['seed'])/u['uid']/arm
        if '--partial' in sys.argv and not (d/'SHA256SUMS').exists():continue
        m=read(d/'meta.json')['polished']
        if m['all_safety_ok']:continue
        with np.load(d/'polished.npz',allow_pickle=False) as p:
            token=p['token']
            idx={(i,k):j for j,(i,k) in enumerate(zip(token,p['atom_name']))}
            labels=[f'{b}{i+1}.{k}' for i,k,b in zip(token,p['atom_name'],p['res_name'])]
            x=p['xyz'][0]
        n=int(token.max()+1)
        with np.load(d/'polished_ions.npz',allow_pickle=False) as p:
            x=np.concatenate((x,p['xyz'][0]),axis=0)
            token=np.r_[token,n,n+1]
            labels+=['K0','K1']
        eligible=np.triu(token[:,None]!=token[None,:],1)
        for i in range(n-1):
            a,b=idx[i,"O3'"],idx[i+1,'P']
            eligible[a,b]=eligible[b,a]=False
        i,j=np.where(eligible)
        dist=np.linalg.norm(x[i]-x[j],axis=-1)
        assert int((dist<2).sum())==m['all_clash_lt20']
        assert int((dist<1.5).sum())==m['all_clash_lt15']
        tail=read(d/'tail.json')
        for z in np.argsort(dist):
            if dist[z]>=2:break
            records.append([u['id'],u['uid'],arm,labels[i[z]],labels[j[z]],float(dist[z]),
                sum(v['rollbacks'] for v in tail),sum(v['rejected'] for v in tail),tail[-1]['bad_end']])
print(*records,sep='\n')
if '--partial' not in sys.argv:
    with (here/'clashes.tsv').open('x') as f:
        t=csv.writer(f,delimiter='\t',lineterminator='\n')
        t.writerow('id uid arm atom1 atom2 distance rollbacks rejected last_bad_end'.split())
        t.writerows(records)
