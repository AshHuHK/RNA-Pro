"""Frozen three-fold proposals only. This process never imports an evaluator or reads structural annotations."""
import os,sys,hashlib,csv,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
T=D.parents[1];ROOT=T.parent
RF=ROOT/'work_rfmcofold_v4_g4_20261230'
PH=RF/'phase1'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and not (D/'oof_candidates.sha256').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def check():
    for line in (D/'oof_inputs.sha256').read_text().splitlines():
        val,p=line.split('  ',1);assert sha(ROOT/p)==val,p
    assert sha(RF/'results/routes.tsv')=='c8ccb3b1b219342890c03ce51cc7a88c624209e98d17ab53778721d0b471521e'
    assert sha(RF/'results/canonical.npz')=='d7a8b50c4b101e204756aa69128f2a74d509b1c67f4360698d42253770172c65'
    assert sha(RF/'results/cwh.npz')=='a9fabe3217275578bf51bbe77d58eaf09d1d094c990b72c32fc8bacad4254aa7'
    assert sha(T/'audits/b03_panel_audit/runlist_Post21.tsv')=='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
check()
sys.path[:0]=[str(PH/'joint'),str(PH),str(ROOT/'work_unified_decoder_v5_20261227/src')]
from decode import decode_g4
from paths.predict import propose
def main():
    out={};seqs=rows(T/'audits/b03_panel_audit/runlist_Post21.tsv')
    routes={r['id']:r for r in rows(RF/'results/routes.tsv')}
    assert len(seqs)==12
    with np.load(RF/'results/canonical.npz',allow_pickle=False) as canon,np.load(RF/'results/cwh.npz',allow_pickle=False) as cwh:
        for item in seqs:
            k=item['id'];r=routes[k];seq=item['sequence'];n=len(seq)
            assert hashlib.sha256(seq.encode()).hexdigest()==item['sha256']==r['chain_sha256']
            if not r['teacher']:
                assert k=='8FYH' and r['route']=='no_fold'
                out[k]=dict(seq=seq,fold=None,key=None,status='no_fold',candidates=[])
                continue
            assert r['teacher'] in ('fold1','fold2','fold3') and r['route']=='ok'
            assert r['same_pdb']==r['exact']=='False'
            key=r['teacher']+'_'+k
            h=cwh[key];p=canon[key]
            for mat in (h,p):
                assert mat.shape==(n,n) and np.isfinite(mat).all() and 0<=mat.min()<=mat.max()<=1
            h0=h.tobytes();p0=p.tobytes()
            side=decode_g4(p,seq,h,include_g4=True)['g4']
            assert h.tobytes()==h0 and p.tobytes()==p0
            slots=side['candidates'];rules=list(propose(h,seq))
            assert 0<len(slots)==len(rules)<=5 and rules[0]=='top8'
            assert [v['slot'] for v in slots]==list(range(1,len(slots)+1))
            assert rules==[v['candidate']['rule'] for v in slots]
            out[k]=dict(seq=seq,fold=r['teacher'],key=key,status='ok',cwh_sha=hashlib.sha256(h0).hexdigest(),
                        canonical_sha=hashlib.sha256(p0).hexdigest(),candidates=slots)
            print(k,key,rules)
    assert len(out)==12 and sum(r['status']=='ok' for r in out.values())==11
    check()
    p=D/'oof_candidates.json'
    with p.open('x') as h:json.dump(out,h,allow_nan=False,sort_keys=True);h.write('\n')
    with (D/'oof_candidates.sha256').open('x') as h:
        for f in (D/'generate_oof.py',D/'oof_inputs.sha256',p):h.write(sha(f)+'  '+f.name+'\n')
    print('frozen',sha(p))
if __name__=='__main__':main()
