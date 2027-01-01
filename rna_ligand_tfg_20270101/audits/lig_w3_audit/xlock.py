"""Independently lock trajectories and native confidence rankings before measuring structures."""
from tools55 import *
from locks import check_run,gate,V2,V1,confidence,rank
from Bio.SeqUtils import seq1
ROSTER='1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec'
GRAPH='d9c24e04d1b2c235ad6fe992f8199e79b4d50fa7139f2e46d927bebcb1d00504'
Z={r['id']:r for r in read(checkp(D/'eligible.tsv',ROSTER))}
G=load(checkp(B/'graphs.json',GRAPH))
F={'v1def':B,'v2':P}
def group(home,k,s):return home/'results'/k/str(s)/'L0'
def inspect_input(p,r):
    data,=load(p);assert data['name']=='xray' and set(data)=={'name','sequences'}
    items=[]
    for x in data['sequences']:
        kind,=x.keys();d=x[kind]
        if kind=='ligand':assert d==dict(count=int(r['n_lig']),ligand='CCD_'+r['ccd'])
        else:assert set(d)=={'count','sequence'}
        items+=[(kind,d.get('sequence',d.get('ligand')))]*d['count']
    assert items==[('rnaSequence',s) for s in r['seq'].split(',')]+[('proteinChain',s) for s in r['protein'].split(',') if s]+[('ligand','CCD_'+r['ccd'])]*int(r['n_lig'])
def layout(v,row):
    chains=list(dict.fromkeys(v['chain_id'].tolist()))
    specs=[('rna',s) for s in row['seq'].split(',')]+[('protein',s) for s in row['protein'].split(',') if s]+[('ligand',row['ccd'])]*int(row['n_lig'])
    start=token=0;result=[]
    for (kind,seq),ch in zip(specs,chains,strict=True):
        take=np.flatnonzero(v['chain_id']==ch);end=start+len(take)
        assert np.array_equal(take,np.arange(start,end))
        stop=token+(len(seq) if kind!='ligand' else len(G[seq]['names']))
        assert np.array_equal(np.unique(v['token'][take]),np.arange(token,stop))
        if kind=='ligand':
            assert len(take)==len(G[seq]['names']) and set(v['res_name'][take])=={seq}
            assert dict(zip(v['atom_name'][take],v['element'][take]))==dict(zip(G[seq]['names'],G[seq]['elements']))
        else:
            for j in take:
                res=str(v['res_name'][j]);i=int(v['token'][j])-token
                assert (seq1(res) if kind=='protein' else res)==seq[i]
        result.append(dict(chain=ch,kind=kind,atoms=[start,end],tokens=[token,stop]))
        start=end;token=stop
    assert start==len(v['token']) and not set(v['element'])&{'H','D'}
    return result
def host(m):
    home=F[m];wt=V1 if m=='v1def' else V2
    checkp(home/'xray_confirm_inputs.tsv',ROSTER);checkp(home/'graphs.json',GRAPH)
    data=[]
    job,=[q.parent for q in home.glob('*/verified.json') if (q.parent/'host.json').exists()]
    for k,r in Z.items():
        seq=r['seq'].replace(',','')
        for s in SEEDS3:
            p=group(home,k,s);verify(p);z=load(p/'meta.json')
            assert (z['name'],z['seed'],z['arm'],z['weights'],z['seq_sha'],z['roster_sha'])==(k,s,'L0',wt,digest(seq.encode()),ROSTER)
            assert z['updates']==200 and z['vjps']==z['n_mg']==0 and z['copies']==int(r['n_lig'])
            for f,h in [('input.json','input_sha'),('features.json','features_sha'),('steps.json','trace_sha'),('raw.npz','raw_sha'),('raw_conf.json','conf_sha'),('tape.npz','tape_sha')]:checkp(p/f,z[h])
            assert len(set(load(p/'steps.json')))==200
            inspect_input(p/'input.json',r)
            with np.load(p/'raw.npz',allow_pickle=False) as npz:
                v=dict(npz)
                assert layout(v,r)==z['chain_layout']
                assert all(digest(v[t].tobytes())==h for t,h in z['atoms_sha'].items())
                assert v['xyz'].dtype==np.float32 and v['xyz'].shape==(1,z['atoms'],3) and np.isfinite(v['xyz']).all()
            assert z['atom_order_sha']==digest(json.dumps(z['atoms_sha'],sort_keys=True).encode())
            data.append(dict(base=m,target=k,seed=s,arm='L0',raw_sha=z['raw_sha'],tape_sha=z['tape_sha'],order=z['atom_order_sha'],
                 input_sha=z['input_sha'],features=z['features_sha'],score=confidence(p)))
    rank(data);assert len(data)==15
    check_run(home,job,data,wt)
    info=gate(job/('L0_paired' if home==B else 'gate0'),group(home,next(iter(Z)),20270121))
    for k in Z:
        assert len({q['order'] for q in data if q['target']==k})==1
        assert len({q['tape_sha'] for q in data if q['target']==k})==3
    return dict(ranks=data,gate=info)
def cross():
    a,b=[load(D/('ranks_'+m+'.json'))['ranks'] for m in MODELS]
    full=[]
    for u,v in zip(a,b,strict=True):
        for t in 'target seed order input_sha features tape_sha'.split():assert u[t]==v[t],(u['target'],u['seed'],t)
        k=u['target'];s=u['seed'];p,q=group(P,k,s),group(B,k,s)
        for n in ['raw.npz','tape.npz']:
            with np.load(p/n,allow_pickle=False) as r,np.load(q/n,allow_pickle=False) as w:
                assert set(r)==set(w) and all(eq(r[x],w[x]) for x in r if x!='xyz')
                if n=='tape.npz':
                    assert set(r)=={'eps','eps0','sample_id','translation','rotation','schedule'} and r['eps'].shape[0]==200
                    assert all(np.isfinite(r[x]).all() for x in r)
        full.append({t:u[t] for t in ['target','seed','order','input_sha','features','tape_sha']})
    table(D/'cross.tsv',full);print('exact pairs',len(full))
if __name__=='__main__':
    m=sys.argv[1]
    if m=='cross':cross()
    else:
        z=host(m);print(m,len(z['ranks']),z['gate']);put(D/('ranks_'+m+'.json'),z)
