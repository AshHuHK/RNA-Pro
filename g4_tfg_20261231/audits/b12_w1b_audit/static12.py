"""CPU only, separate from sampling. Reapply V2 to V1 endpoints, keeping diagnostics outside primary denominators."""
from common12 import *
from types import SimpleNamespace
sys.path[0:0]=[str(SRC),str(T/'exp/w1_pilot/src'),str(T.parent/'work_v3_multimodal_tfg_20261225/shared_engine')]
import torch,v3_tfg_core,safe7_v2 as v2
v3_tfg_core.lock_fp32_deterministic()
torch.set_num_threads(1)
def features(r):
    f=T/r['source']
    assert sha(f)==r['pred_sha']
    with np.load(f) as data:
        raw=data['xyz']
        res=data['res_name'].tolist()
        names=data['atom_name'].tolist()
        chains=data['chain_id'].tolist()
        tok=data['token'].tolist()
    seq=IDX[r['id']]['seq']
    if r['arm']=='K2':
        with np.load(f.parent/'polished_ions.npz') as y:
            raw=np.concatenate([raw,y['xyz']],axis=1)
            res.extend(y['res_name'].tolist());names.extend(['K','K']);chains.extend(y['chain_id'].tolist())
            tok.extend([len(seq),len(seq)+1])
    x=torch.from_numpy(raw)
    a=v2.topology(dict(s_inputs=x,input_feature_dict=dict(atom_to_token_idx=torch.tensor(tok))),
        SimpleNamespace(atom_name=names,res_name=res,chain_id=chains),seq)
    return x,a,seq
def audit_one(r):
    if (T/'STOP').exists():raise SystemExit(3)
    x,a,seq=features(r)
    keys=[(int(i),str(n)) for i,n in zip(a.token,a.names)]
    # Re-derive exactly the inter-residue 1-2 and 1-3 exclusions from the CCD graph + polymer links.
    idx={k:i for i,k in enumerate(keys)}
    graph=defaultdict(set)
    edges=a.ccd_edges.tolist()+[[idx[i,"O3'"],idx[i+1,'P']] for i in range(len(seq)-1)]
    for i,j in edges:graph[i].add(j);graph[j].add(i)
    skip={(min(i,j),max(i,j)) for i,j in edges if a.token[i]!=a.token[j]}
    skip|={(min(i,j),max(i,j)) for ns in graph.values() for i,j in combinations(ns,2) if int(a.token[i])!=int(a.token[j])}
    tok=np.array(a.token.tolist()+list(range(len(seq),len(seq)+a.n_ions)))
    expected=np.triu(tok[:,None]!=tok[None,:],1)
    for i,j in skip:expected[i,j]=False
    assert len(skip)==5*(len(seq)-1) and np.array_equal(expected,a.v2_ok.numpy())
    logs=[]
    for _ in range(40):
        x,log=v2.polish(x,a)
        assert torch.isfinite(x).all() and log['max_atom_move']<=.1001
        logs.append(log)
    xyz=x[0].numpy().astype(float)
    p=dict(zip(keys,xyz[:a.n_rna]))
    ions=xyz[a.n_rna:]
    extra=[float(np.linalg.norm(ion-v)) for ion in ions for v in p.values()]+[float(np.linalg.norm(v-u)) for u,v in combinations(ions,2)]
    c=frozen.safety(p,len(seq));b=bonds.audit(p,seq);h=allatom.assess_probe(p,seq)
    wrong=sum(frozen.determinant(p,i,base)<=0 for i,base in enumerate(seq))
    attack=sum(t<2 for t in extra)
    assert c['missing_link']==b['missing_intra']==0
    safe=not any([wrong,attack,b['outliers'],c['break_gt2'],c['short_lt13'],c['lt20']])
    assert safe==v2.safety(x,a)['all_safety_ok']
    return dict(id=r['id'],arm=r['arm'],budget=r['budget'],phase=r['phase'],orig_sha=r['pred_sha'],
                before15=r['full_lt15'],after15=c['lt15']+sum(t<1.5 for t in extra),
                before20=r['full_lt20'],after20=c['lt20']+attack,
                before_ccd=r['outliers'],after_ccd=b['outliers'],bad_link=c['break_gt2']+c['short_lt13'],
                nonpositive=wrong,pass_after=safe,before_probe=r['clashscore'],after_probe=h['clashscore'],
                backtracks=sum(z['rollbacks'] for z in logs),n_excluded=len(skip))
def main():
    locks()
    rs=load(B9/'endpoints.json')
    jobs=[r for r in rs if r['stage']=='polished' and (r['phase']=='pilot' or
          (r['id']=='7SXP' and r['seed']==S0 and r['arm']=='K2'))]
    assert len(jobs)==53
    with ProcessPoolExecutor(max_workers=2) as pool:data=list(pool.map(audit_one,jobs))
    output('static',data)
    for phase in ('pilot','ion'):
        rows=[r for r in data if r['phase']==phase]
        print(phase,len(rows),{k:sum(r[k] for r in rows) for k in ['before20','after20','before_ccd','after_ccd','pass_after']},
              'probe',mean(r['before_probe'] for r in rows),mean(r['after_probe'] for r in rows),
              'worse',sum(r['after_probe']>r['before_probe'] for r in rows))
if __name__=='__main__':main()
