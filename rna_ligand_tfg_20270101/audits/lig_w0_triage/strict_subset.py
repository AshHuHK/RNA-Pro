"""Generate only candidate source IDs. No training, labels, or embeddings loaded."""
import csv,json,hashlib,collections,os
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parents[2]/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222/data'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and not (D/'SHA256SUMS').exists()
def rows(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mer(s):
    n=s.upper().replace('T','U')
    return {n[i:i+20] for i in range(len(n)-19)}
def families(row):
    return set(row['chain_family_ids'])|{row['primary_family_id']}
O={v['id']:v for v in rows(D/'ordinal.tsv')}
assert len(O)==1999 and all('1900-01-01'<v['ordinal1']<='2021-09-30' for v in O.values())
I=D.parent/'lig_b43_review/w0_inputs.tsv'
assert sha(I)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
test=set().union(*(mer(r['seq']) for r in rows(I)))
pure={};ids=set();badfam=set()
for split in ['train','dev']:
    pure[split]=[]
    p=W/('omni_temporal_'+split+'.jsonl')
    for i,t in enumerate(p.read_text().splitlines(),1):
        r=json.loads(t);k=r['pdb'].upper()
        if r['context'] not in ['pure_mono','pure_multi']:continue
        assert k in O and k not in ids and r['fr3d_covered']
        ids.add(k)
        hit=any(mer(s)&test for s in r['sequences'])
        if hit:badfam.update(families(r))
        pure[split].append((k,i,hashlib.sha256(t.encode()).hexdigest(),r,hit))
devfam=set().union(*(families(r) for _,_,_,r,_ in pure['dev']))
print('seed families',len(badfam),'dev families',len(devfam))
# Close the declared family graph to prevent a multichain example serving as a bridge.
for group in [badfam,devfam]:
    prev=-1
    while prev!=len(group):
        prev=len(group)
        for k,i,h,r,hit in pure['train']+pure['dev']:
            s=families(r)
            if group&s:group.update(s)
final=[];famset={};sset={}
for split in pure:
    famset[split]=set();sset[split]=set()
    c=collections.Counter()
    for k,i,h,r,hit in pure[split]:
        groups=families(r)
        reason='direct20' if hit else 'family20' if groups&badfam else 'dev_family' if split=='train' and groups&devfam else 'candidate'
        c[reason]+=1
        if reason!='candidate':continue
        sset[split].update(r['sequences']);famset[split].update(groups)
        final.append(dict(split=split,id=k,ordinal1=O[k]['ordinal1'],row=i,sha_line=h,context=r['context'],families=','.join(sorted(groups)),n_nt=r['tot_rna_nt'],lengths=','.join(map(str,r['chain_lengths']))))
    print(split,len(pure[split]),c,'groups',len(famset[split]),'unique seq',len(sset[split]))
    z=[r for r in final if r['split']==split]
    print('mono',sum(r['context']=='pure_mono' for r in z),'<=128',sum(r['n_nt']<=128 for r in z),'total nt',sum(r['n_nt'] for r in z))
    assert all(not (mer(s)&test) for s in sset[split])
assert not (famset['train']&famset['dev']) and not (sset['train']&sset['dev'])
assert not (set().union(*(mer(s) for s in sset['train']))&set().union(*(mer(s) for s in sset['dev'])))
with (D/'pure_candidates.tsv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=final[0],delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(final)
print('no train/dev family, sequence or 20-mer overlap; W0 direct 20-mer overlap zero')
print('candidate file',sha(D/'pure_candidates.tsv'))
