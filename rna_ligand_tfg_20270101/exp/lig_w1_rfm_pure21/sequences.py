"""Sequence overlap checks after prediction seal. No reference labels or per-target scoring."""
from pathlib import Path
import csv,hashlib,json,itertools,os,difflib
W=Path(__file__).resolve().parent
assert not (W/'SHA256SUMS').exists() and (W/'blind_preds_w0/SHA256SUMS').is_file()
assert os.environ['CUDA_VISIBLE_DEVICES']==''
p=W/'blind_preds_w0'
def read(q):return list(map(json.loads,q.open()))
def mers(s):return {s[i:i+20] for i in range(len(s)-19)}
def sha(s):return hashlib.sha256(s.encode('ascii')).hexdigest()
def profile(i,a,j,b,label):
    words=mers(a)&mers(b)
    if words or a==b:
        m=difflib.SequenceMatcher(None,a,b,autojunk=False).find_longest_match()
        return dict(id1=i,id2=j,scope=label,len1=len(a),len2=len(b),exact=a==b,n_shared=len(words),longest=m.size,first1=m.a+1,first2=m.b+1,
              hash1=sha(a),hash2=sha(b),kmer_sha=sha('|'.join(sorted(words))))
v={r['id']:r['seq'][0] for r in read(p/'input.jsonl')}
manifest=json.loads((p/'manifest.json').read_bytes())
results=[]
for i,j in itertools.combinations(v,2):
    profile_ij=profile(i,v[i],j,v[j],'inference')
    if profile_ij:results.append(profile_ij)
for q in read(W/'prep/ids.jsonl'):
    for ch,seq in enumerate(q['seq']):
        for k,a in v.items():
            pair=profile(k,a,q['id']+'_'+q['auth'][ch],seq,q['split'])
            if pair:results.append(pair)
assert all(r['id1'] not in manifest['w0'] for r in results if r['scope'] in ['train','dev'])
with (W/'sanity/overlap_evidence.tsv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(results)
for r in results:print(*(r[k] for k in list(r)[:10]))
