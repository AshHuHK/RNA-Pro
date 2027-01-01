"""Exploratory test of nonspecific changes on all twelve paired trajectories."""
from lig import *
from statistics import mean
from scipy.spatial.distance import pdist
def rg(x):
    x=x.astype(float)
    v=math.sqrt(np.sum((x-x.mean(0))**2)/len(x))
    assert abs(v-math.sqrt(np.sum(pdist(x)**2))/len(x))<1e-8
    return v
def compact(z):
    obs={};allrows=[]
    for r in z:
        p,_=locations('blind',r);k=r['target']
        path=p/(r['state']+'.npz');assert sha(path)==r['pose_sha']
        with np.load(path,allow_pickle=False) as f:
            ca=(f['atom_name']=="C1'")&(f['token']<len(L.Q[k]['seq']))
            x=f['xyz'][0,ca].astype(float)
            assert np.array_equal(f['token'][ca],np.arange(len(x))) and len(x)==len(L.Q[k]['seq'])
            mask=f['token']>=len(x);centroid=f['xyz'][0,mask].astype(float).mean(0)
        dist=cdist(x,x)[np.triu_indices(len(x),6)]
        assert len(dist)>0
        a=dict(target=k,seed=r['seed'],arm=r['arm'],state=r['state'],rank=r['rank'],w0_rank=r['w0_rank'])
        b=dict(rg=rg(x),far_pair_mean=float(dist.mean()),contacts12=int(np.sum(dist<12)),
               ligand_radius=float(np.linalg.norm(centroid-x.mean(0))),pli=r['pli'],lddt30=r['lddt30'],lrms=r['lrms'])
        obs[k,r['seed'],r['state'],r['arm']]=(a,b)
    for (k,s,t,arm),(a,b) in obs.items():
        _,w=obs[k,s,t,NO]
        diff={('delta_'+n):q-w[n] for n,q in b.items()}
        allrows.append(dict(**a,**b,**diff,rg_pct=100*diff['delta_rg']/w['rg']))
    assert len(allrows)==144
    return allrows
def main():
    data=compact(load(X/'blind_scores.json'));out=[]
    for t in STATES:
        for a in ARMS:
            g=[z for z in data if z['state']==t and z['arm']==a]
            assert len(g)==12
            for k in ['all',*W0]:
                q=[z for z in g if k=='all' or k==z['target']]
                out.append(dict(state=t,arm=a,target=k,n=len(q),shrank=sum(x['delta_rg']<0 for x in q),
                       **{n:mean(r[n] for r in q) for n in q[0] if n.startswith('delta_') or n=='rg_pct'}))
                if k=='all' and t=='with_rollback':print(dump(out[-1]))
    table(X/'compactness.tsv',data);table(X/'compactness_mean.tsv',out)
if __name__=='__main__':main()
