"""Supplemental post-lock diagnostics. Leave all frozen decisions unchanged."""
from lig_eval_core import *
from lock import models,guard
from scipy.spatial.distance import cdist,pdist
from scipy.sparse.csgraph import shortest_path
guard(D,'methods.sha256');guard(D,'ranking.sha256')
PT=Chem.GetPeriodicTable()
def ratio(key,u,xyz,labels,els,covalent=False):
    rad=PT.GetRcovalent if covalent else PT.GetRvdw
    d=cdist(u,xyz)
    a=np.array([rad(z) for z in G[key]['elements']])
    b=np.array([rad(z) for z in els])
    cutoff=.75*(a[:,None]+b[None,:]);s=d/cutoff
    i,j=np.unravel_index(s.argmin(),s.shape)
    return dict(lig=G[key]['names'][i],other=labels[j],dist=float(d[i,j]),limit=float(cutoff[i,j]),ratio=float(.75*s[i,j]),n=int((s<1).sum()))
def one(r):
    p=models[r['base']]/'results'/r['target']/str(r['seed'])/r['arm']
    conf=load(p/'raw_conf.json')['summary_confidence']
    sr=F(.8)*F(conf['iptm'])+F(.2)*F(conf['ptm'])+F(.5)*F(conf['disorder'])-F(100)*F(conf['has_clash'])
    assert sr==r['ranking_score'] and conf['num_recycles']==10
    k=r['target'];x,u,ions=pred(p/'raw.npz',k,r['mg_pred'])
    assert len(ions)==2*(r['arm']=='L0_MG2')
    key=Q[k]['ccd']
    xx=pts(list(x.values()));ii=np.array([a for a,b in x]);names=np.array([b for a,b in x])
    a,b=np.where(np.triu(cdist(xx,xx)<2,1))
    assert (ii[a]<=ii[b]).all()
    bad=(ii[a]!=ii[b])&~((ii[a]+1==ii[b])&(names[a]=="O3'")&(names[b]=='P'))
    rr=norm(xx[a[bad]].astype(float)-xx[b[bad]])
    topology=shortest_path(Chem.GetAdjacencyMatrix(graph(key)),directed=False,unweighted=True)
    ll=cdist(u,u)[np.triu(topology>2,1)]
    for cat,d in [('rr',rr),('rl',cdist(xx,u)),('ri',cdist(xx,ions)),('li',cdist(u,ions)),('ii',pdist(ions)),('ll',ll)]:
        for tag,lim in [('15',1.5),('20',2.)]:assert r[cat+tag]==int((d<lim).sum())
    result=ratio(key,u,xx,[f"{Q[k]['seq'][i-1]}{i}.{a}" for i,a in x],[a[0] for i,a in x])
    z=load(D/'per_pose'/(r['id']+'.json'))['details']['pb_full']
    assert result['n']==z['numbers']['num_pairwise_clashes_protein']
    assert (result['n']==0)==z['tests']['minimum_distance_to_protein']
    mg={}
    if len(ions):
        mg=ratio(key,u,ions,['MG1','MG2'],['Mg','Mg'],True)
        assert mg['n']==z['numbers']['num_pairwise_clashes_inorganic_cofactors']
        assert (mg['n']==0)==z['tests']['minimum_distance_to_inorganic_cofactors']
    return dict(id=r['id'],rank=r['rank'],lrms=r['lrms'],valid=r['valid'],ranking_score=float(sr),native_has_clash=int(conf['has_clash']),
        full20=r['full20'],**result,**{'mg_'+name:val for name,val in mg.items()},PB=r['pb_pass'],safe=r['safe'],D=r['D'])
data=load(D/'seeds.json')
result=[one(r) for r in data]
for subset in [result,[r for r in result if r['rank']==1]]:
    print(len(subset),'native has clash',sum(r['native_has_clash'] for r in subset),'any <2 missed',sum(not r['native_has_clash'] and r['full20']>0 for r in subset),
          'PB failure missed by zero <2',sum(r['full20']==0 and not r['PB'] for r in subset))
out('forensics',result)
