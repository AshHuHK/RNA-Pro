"""Reference-free threshold replay, real and shuffled graph audit."""
import csv,json,os,hashlib,sys
import numpy as np
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent;T=D.parents[1]
P=D.parent/'lig_w1_rfm_pure21/blind_preds_w0'
B=T/'audits/lig_w1_audit/chem_count_alignment.json'
I=T/'audits/lig_b43_review/w0_inputs.tsv'
K=['7EOI','9BZC','8D28','8KHH']
assert not os.environ['CUDA_VISIBLE_DEVICES'] and __debug__
def guard(e,a):
    if e!='open' or not isinstance(a[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if p.is_relative_to(T) and p not in (B,I,D/'blind.json',D/'extract_blind.py',D/'graph_check.json') and not p.is_relative_to(P) and not p.is_relative_to(D/'runtime'):raise PermissionError(p)
sys.addaudithook(guard)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'SHA256SUMS')=='a9cd6a88449b3e5f79bc95fb62d66a1efffae397ff78708149f5bd5616c6e6c2'
assert sha(B)=='279d8ad76604b1194be297526f95718a7c3745e609081cec666b3adad8096ca4'
assert sha(I)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
for line in (P/'SHA256SUMS').read_text().splitlines():
    h,f=line.split('  ',1);assert sha(P/f)==h
base=json.loads(B.read_bytes())
assert base['source']==sha(P/'SHA256SUMS')
mf=json.loads((P/'manifest.json').read_bytes())
sequence={r['id']:r['seq'] for r in csv.DictReader(I.open(),delimiter='\t')}
data=list(csv.DictReader((P/'edges_w0.tsv').open(),delimiter='\t'))
result={};logs={}
for k in K:
    seq=sequence[k];n=len(seq)
    rows=[r for r in data if r['id']==k]
    a=[(int(r['i'])-1,int(r['j'])-1,r['lw']) for r in rows]
    with np.load(P/(k+'.npz'),allow_pickle=False) as z:
        assert z['seq_sha'].item()==hashlib.sha256(seq.encode()).hexdigest()
        assert z['model_sha'].item()==mf['model_sha']
        lw=z['lw18'];cl=z['classes'].tolist();threshold=z['thresholds']
        assert cl==mf['classes'] and lw.shape==(n,n,18) and np.isfinite(lw).all()
        assert np.array_equal(threshold,np.array([mf['thresholds']['cww']]+[mf['thresholds']['nc17']]*17,np.float32))
        got=sorted((int(i),int(j),cl[c]) for i,j,c in zip(*np.where(lw>=threshold)) if i<j)
        assert sorted(a)==got
        for r,(i,j,c) in zip(rows,a):assert float(r['p'])==float(lw[i,j,cl.index(c)])
    dec=base['variants'][k];b=list(map(tuple,dec['edges']))
    assert dec['status']=='feasible' and len(a)==len(b)
    def deg(z):return Counter(i for e in z for i in e[:2])
    def hist(z):return Counter((c,min(4,(j-i).bit_length()-1)) for i,j,c in z)
    def chem(z):return sum(c=='cWW' and seq[i]+seq[j] in ('AU','UA','CG','GC','GU','UG') for i,j,c in z)
    assert deg(a)==deg(b) and hist(a)==hist(b) and chem(a)==chem(b)==dec['true_eligible']==dec['decoy_eligible']
    assert not {e[:2] for e in a}&{e[:2] for e in b}
    for edges in (a,b):
        assert len(edges)==len(set(edges)) and all(0<=i<j<n and c in cl for i,j,c in edges)
    logs[k]=dict(n=n,edges=len(a),nc=[e for e in a if e[2]!='cWW'],canonical=chem(a),typed_moves=dec['typed_degree_delta'],
        seq_sha=hashlib.sha256(seq.encode()).hexdigest(),npz=sha(P/(k+'.npz')))
    result[k]=dict(blind=a,shuffle=b)
    print(k,len(a),chem(a),logs[k]['nc'])
for path,obj in [(D/'blind.json',result),(D/'graph_check.json',logs)]:
    content=json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n'
    if path.exists():assert content==path.read_text()
    else:
        with path.open('x') as f:f.write(content)
    print(sha(path),path.name)
