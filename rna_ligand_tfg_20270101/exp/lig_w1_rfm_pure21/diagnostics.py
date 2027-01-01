"""Read-only post-lock analysis of development sensitivity and sequence-only coverage. No structure inputs."""
from pathlib import Path
import os,sys,csv,collections
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from network import *
from offline import guard,deny_network
guard([]);deny_network()
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (W/'SHA256SUMS').exists()
P=W/'blind_preds_w0';F=W/'frozen';D=W/'sanity'
verify(P);verify(F);verify(W/'prep')
m=load(P/'manifest.json');c=load(F/'criteria.json')
assert m['frozen']==sha(F/'SHA256SUMS') and c['model_sha']==m['model_sha']==sha(F/'model.pt')
def table(q,rows):
    with (D/q).open('x') as f:
        w=csv.DictWriter(f,delimiter='\t',fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def kmers(seqs,n=20):return set(s[i:i+n] for s in seqs for i in range(len(s)+1-n))
def groups(rows):
    comps={}
    for row in rows:
        tokens=set(row['fams'])|set(row['seq'])|kmers(row['seq'])
        ids={row['id']}
        for key,(g,t) in list(comps.items()):
            if t&tokens:ids|=g;tokens|=t;del comps[key]
        comps[min(ids)]=(ids,tokens)
    return comps
D.mkdir()
ids=lines(W/'prep/ids.jsonl');a=[q for q in ids if q['split']=='train'];b=[q for q in ids if q['split']=='dev']
g1,g2=groups(a),groups(b);print('clusters train,dev',len(g1),len(g2))
assert not set.union(*(t for _,t in g1.values()))&set.union(*(t for _,t in g2.values()))
z=np.load(F/'dev_truth.npz',allow_pickle=False);p=np.load(F/'dev.npy',allow_pickle=False);y=z['y'];pdb=z['pdb']
selected=[r for r in csv.DictReader((F/'per_structure.tsv').open(),delimiter='\t') if r['model']==c['tag'] and r['metric']=='nc17']
positive=[r for r in selected if int(r['n_true']) or int(r['n_pred'])]
print('NC support and calls',[(r['id'],r['n_true'],r['n_pred'],r['tp']) for r in positive])
print('NC concentration',[(k,sorted(gs),int(y[np.isin(pdb,list(gs)),1:].sum())) for k,(gs,t) in g2.items() if gs&set(c['dev_nc_pdb'])])
write(D/'clusters.json',{k:sorted(v[0]) for k,v in g2.items()})
for part,idx in [('cww',slice(0,1)),('nc17',slice(1,None))]:
    v=p[:,idx];t=c['thresholds'][part]
    print(part,'threshold',t,'n_eq',int((v==t).sum()),'n_eps1e-6',int((abs(v-t)<1.e-6).sum()))
kset={r['id']:r for r in lines(P/'input.jsonl')};summary=[]
S={split:set(t for r in ids if r['split']==split for t in r['seq']) for split in ['train','dev']}
K={split:kmers(ts) for split,ts in S.items()};w0seq={kset[k]['seq'][0] for k in m['w0']}
for n,q in kset.items():
    seq=q['seq'][0];terms=kmers([seq]);core=n in m['w0']
    blob=(P if core else P/'extension')/(n+'.npz')
    with np.load(blob,allow_pickle=False) as f:
        assert f['seq_sha']==hashlib.sha256(seq.encode()).hexdigest()
        assert f['model_sha']==c['model_sha'] and f['classes'].tolist()==c['classes']
        v=f['lw18'];assert np.array_equal(v,v.transpose(1,0,2)[:,:,f['reverse']])
        mask=(v>=f['thresholds'])&np.triu(np.ones((len(seq),len(seq)),bool),1)[:,:,None]
        if core:
            edges={(i+1,j+1,LW[h],float(v[i,j,h])) for i,j,h in zip(*np.nonzero(mask))}
            given={(int(r['i']),int(r['j']),r['lw'],float(r['p'])) for r in csv.DictReader((P/'edges_w0.tsv').open(),delimiter='\t') if r['id']==n}
            assert given==edges
        facts=dict(id=n,panel='w0' if core else 'reserve',L=len(seq),exact_train=seq in S['train'],exact_dev=seq in S['dev'],
           kmer_train=len(terms&K['train']),kmer_dev=len(terms&K['dev']),
           kmer_other_w0=len(terms&kmers([kset[k]['seq'][0] for k in m['w0'] if k!=n])))
        if core:
            assert not any(facts[t] for t in ['exact_train','exact_dev','kmer_train','kmer_dev'])
            cw=mask[:,:,0];nc=mask[:,:,1:]
            facts.update(cww=int(cw.sum()),nc17=int(nc.sum()),shared_pairs=int((cw&nc.any(-1)).sum()),
                         multi_nc=int((nc.sum(-1)>1).sum()),multi_cww=int(((cw|cw.T).sum(1)>1).sum()))
        else:facts.update(cww=None,nc17=None,shared_pairs=None,multi_nc=None,multi_cww=None)
        summary.append(facts)
table('sequence_overlap.tsv',summary)
for group in ['w0','reserve']:
    t=[r for r in summary if r['panel']==group]
    print(group,'20mer vs train/dev',[(r['id'],r['kmer_train'],r['kmer_dev']) for r in t if r['kmer_train'] or r['kmer_dev']])
print('w0 edge counts',[(r['id'],r['cww'],r['nc17'],r['shared_pairs'],r['multi_nc'],r['multi_cww']) for r in summary if r['panel']=='w0'])
print('w0 edge totals',{k:sum(r[k] for r in summary if r['panel']=='w0') for k in ['cww','nc17','shared_pairs','multi_nc','multi_cww']})
