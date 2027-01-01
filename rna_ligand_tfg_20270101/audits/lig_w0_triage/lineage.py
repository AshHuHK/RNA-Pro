"""Independent reproduction from training-only sources. No imports from the projects or A."""
import json,hashlib,re,gzip,csv,os,sys,collections,itertools
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
D=Path(__file__).resolve().parent
R=D.parents[2]
A=D.parents[1]/'exp/lig_w0_v2/ts14k_lineage_audit'
B=D.parent/'lig_b43_review'
V=R/'RFMcoFold_K1234_training_unified_v4_20261203/data'
W=R/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222'
C=W/'runs/sweetspot_B_temporal_14k'
L=R/'RFMcoFold_multibreak_20261203/long_training_20261204/data'
M=R/'RFMcoFold_dual_20261215/track3_pdb_train/data'
J=R/'RFMcoFold_joint_real_20261214'
Z=R/'RFMcoFold_deployment_20261202/single_chain/normalized'
T=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv')
files={}
def audit(p):
    with p.open('rb') as f:files[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
    return p
def sha(q):return hashlib.sha256(q.encode()).hexdigest()
def digest(r):return sha(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':')))
def tsv(p):return list(csv.DictReader(audit(p).open(),delimiter='\t'))
def lines(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(audit(p),'rt') as f:return [json.loads(t) for t in f if t.strip()]
def norm(s):return s.upper().replace('T','U')
def seqs(r):return list(map(norm,r['sequences'] if 'sequences' in r else [c['sequence'] for c in r['chains']]))
def km(s):return {s[i:i+20] for i in range(len(s)-19)}
def pair_id(r):return digest([r['chains'],r['pairs'],r.get('unknown',[]),bool(r.get('positive_only',False))])
def record(x):print(json.dumps(x,sort_keys=True,allow_nan=False))
assert not (D/'SHA256SUMS').exists() or len(sys.argv)==1
emit=sys.argv[1:]==['--emit']
assert emit or len(sys.argv)==1
Q={v['id']:norm(v['seq']) for v in tsv(B/'w0_inputs.tsv')}
assert len(Q)==8 and files[str(B/'w0_inputs.tsv')]=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
K={k:km(s) for k,s in Q.items()}
dates={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader(audit(T).open()) if '1900-01-01'<r['Release Date']<='2025-06-30'}
cut='2021-09-30'
assert all(cut<dates[k] for k in Q)
sizes=dict(train=1902,dev=50,k23_train=214,mc_train=1003,mc_dev=24,cb_train=2031,strictneg_dev=40,aux_train=674)
pool={f:lines(W/'data'/('omni_temporal_'+f+'.jsonl')) for f in sizes}
assert {f:len(z) for f,z in pool.items()}==sizes
main={q['pdb']:q for q in lines(W.parent/'wave13_omni_data_20261222/OMNI_TEMPORAL_MANIFEST.jsonl')}
mcpool=lines(M/'MC.jsonl')
assert len(mcpool)==1250 and {r['split'] for r in mcpool}=={'train'}
mc_set=set(map(digest,mcpool))
orig=json.loads(audit(J/'SOURCE_FILES.json').read_bytes())
assert all('Ensembles_Borovska_2025' in orig[a+'.tgz'][0] for a in ('10C','37C'))
assert '10.1038/s41587-025-02739-0' in audit(J/'REPORT.md').read_text()
assert "ID='DR'+sha(seq)[:16]" in audit(J/'src/prepare.py').read_text()
assert "r['split']=='train'" in audit(M.parent/'src/isolate.py').read_text()
assert 'draco.jsonl' in audit(M.parent/'src/build.py').read_text()
k3=set(map(digest,lines(V/'K3/train.jsonl')+lines(V/'K3/alternate.train.jsonl')))&set(map(digest,lines(M/'K23.jsonl')))
ref={}
for label,filename in [('canonical','mxfold_canonical_TR0'),('RNAStrAlign','RNAStrAlign600_train'),('bpRNA','spot_full_TR0')]:
    for r in lines(Z/(filename+'.jsonl.gz')):ref[label,r['id']]=(norm(r['sequence']),r['raw_sha256'])
cb={}
for r in lines(L/'matched.jsonl'):
    for view in ['multi']+(['dimer'] if r['k']>2 else []):
        q=r[view]
        s=''.join(seqs(q))
        assert sha(s)==r['parent_sha256'] and all(ref[a['source'],a['id']]==(s,a['sha256']) for a in r['annotations'])
        cb[r['parent_id']+'_k'+str(r['k'])+'_'+view,pair_id(q)]=r
aux={}
for f in ('positive','negative','bprna'):
    for r in lines(V/'aux/common'/(f+'.jsonl')):
        assert ref['canonical',r['aux_parent']][0]==''.join(seqs(r))
        aux[r['id'],pair_id(r)]=r
flags={};primary=set();aliases=set();mismatches=[];hits=[];sizes2={};allsha={};seqset={};mother={};partitions={}
for f,rows in pool.items():
    chains=[];parents=[];src=collections.Counter();dt=[]
    for i,r in enumerate(rows,1):
        a=digest(r);allsha[f,str(i)]=a
        ss=seqs(r);chains+=ss
        assert all(set(s)<=set('ACGUN') for s in ss)
        if f in ('train','dev'):
            p=r['pdb'].upper()
            assert p not in Q and all(r[k]==v for k,v in main[r['pdb']].items())
            dt.append(dates[p])
            assert dates[p]<=cut and r['release_date']<=cut
            if r['release_date']!=dates[p]:mismatches.append((p,r['release_date'],dates[p]))
            src['pure' if r['context'].startswith('pure_') else 'structured' if r['is_structured_rnp'] else 'other']+=1
        elif f.startswith('mc_'):
            assert r['split']=='train' and a in mc_set and len(ss)==1 and sha(ss[0])==r['seq_sha256'] and 'DR'+sha(ss[0])[:16]==r['id']
            src[r['temp']]+=1
        elif f=='k23_train':
            p=r['source_id'].upper(); primary.add(p)
            assert a in k3 and dates[p]<=cut
            dt.append(dates[p])
            for alias in r['source_aliases']:
                h=alias.upper()
                assert h not in Q
                aliases.add(h)
                if h not in dates or dates[h]>cut:flags[h]=dates.get(h,'unresolved_or_outside')
        else:
            tag=(r['id'],pair_id(r))
            v=(aux if f=='aux_train' else cb)[tag]
            s=''.join(ss);parents.append(s)
            if f=='aux_train':assert s==ref['canonical',v['aux_parent']][0]
            else:assert sha(s)==v['parent_sha256']
            src[r['source']+'_'+r['sign']]+=1
        for j,s in enumerate(ss+([''.join(ss)] if f in ('aux_train','cb_train','strictneg_dev') else []),1):
            mers=km(s)
            for k,q in Q.items():
                n=len(mers&K[k])
                if n:hits.append((f,i,j,k,s==q,n,j>len(ss)))
    seqset[f]=set(chains);mother[f]=set(parents)
    sizes2[f]=dict(n=len(rows),nchain=len(chains),sources=src,max_index_date=max(dt,default=None))
assert len(allsha)==5938
overlaps=[]
for tr,dev in itertools.product(('train','k23_train','mc_train','aux_train','cb_train'),('dev','strictneg_dev','mc_dev')):
    overlaps.append([tr,dev,len(seqset[tr]&seqset[dev]),len(mother[tr]&mother[dev])])
print('index and sequence crosscheck')
record(sizes2);record([mismatches,len(primary),len(aliases),flags]);record(overlaps)
print('20mer hits',len(hits),sum(h[4] for h in hits),sorted({h[3] for h in hits}),{h[0] for h in hits})
audit(C/'best_scratch.pt')
assert files[str(C/'best_scratch.pt')]=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18'
done=json.loads(audit(C/'DONE.json').read_bytes())
src=audit(W/'train_rfmcofold_omni_scratch.py').read_text()
log=audit(W/'sweetspot_B_temporal_14k.log').read_text()
assert all(s in src for s in ['rng.choice(mc_rows)','(l_m / ACCUM).backward()','0.10 * f_mc',"if dev_m['score'] > best_score:",'require_embedding=True'])
assert 'mc=1003' in log and 'mc=24' in log
assert 'p_mc=.10' in audit(W.parent/'FINAL_REPORT_WAVE16_TEMPORAL_SWEETSPOT_AND_SIMPLEX_3D.md').read_text()
scores=[]
for row in done['history']:
    dev=row['dev'];q=dev['pure'];u=0.4*q['cww_f1']+0.3*q['inter_f1']+0.2*q['nc17_macro_ap'];v=0.1*dev['f_mc']
    assert q['n']==31 and abs(u+v-dev['score'])<=.00005001 and f"MC={dev['f_mc']:.4f} | S={dev['score']:.4f}" in log
    scores.append([row['step'],dev['score'],round(u,6),round(v,6)])
assert max(scores,key=lambda x:x[1])[0]==done['best_step']==10000
record(scores)
# Only now compare against A's line-level binding and summary. These are never used to derive our numbers.
other={(r['stream'],r['line']):r['stream_row_sha'] for r in tsv(A/'lineage.tsv')}
assert allsha==other
decision=json.loads(audit(A/'decision.json').read_bytes())
assert decision['n_full_chain_occurrences']==sum(h[4] for h in hits) and len(hits)==decision['n_k20_chain_occurrences']
assert decision['decision']=='FAIL' and sorted(k for k,v in flags.items() if v>cut and k in dates)==decision['k23_alias_flags']['post21_alias']
print('training/selection temporal admission FAIL; candidate overlap is distinct from date contamination')
if emit:
    result=dict(streams=sizes2,overlaps=overlaps,hits=hits,aliases=flags,discrepancies=mismatches,selection=scores,
                bound=len(allsha),admit=False,policy='No post-cutoff or unknown training/selection labels; feature bank provenance also needed')
    with (D/'ts14k.json').open('x') as f:json.dump(result,f,sort_keys=True,indent=2)
    with (D/'lineage_inputs.sha256').open('x') as f:
        for k,v in sorted(files.items()):print(v,k,sep='  ',file=f)
