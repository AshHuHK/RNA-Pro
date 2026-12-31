"""No label or coordinates. Reverse/swap the already frozen proposal, using only layer indices."""
import os,sys,hashlib,json,csv
from pathlib import Path
from itertools import product
D=Path(__file__).resolve().parent
TEAM=D.parents[1]
OOF=TEAM/'audits/b15_w1c_audit/oof_candidates.json'
OOF_PIN='0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a'
SRC_PIN='dcf1e9c311081bdb1c66674c0a9a4a0840a5bb40764d09f383c6e3f89c7706dd'
SEQ_PIN='36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
A17=TEAM/'exp/w2_oof_and_multifam'
SEL=A17/'selection/selections_locked.json'
SEED=20261231
RULES=('R0_Slot1','R1_Conf3D','R2_Conf3D_WithF')
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def edges(Q):return {(a,b) for q in Q for a,b in zip(q,q[1:]+q[:1])}
def create(Q):
    assert 2<=len(Q)<=4 and all(len(q)==4 for q in Q)
    assert len(set(sum(Q,[])))==4*len(Q)
    rev=[[q[0]]+q[:0:-1] for q in Q]
    E=edges(Q)
    assert E.isdisjoint(edges(rev)) and {(j,i) for i,j in E}==edges(rev)
    def spans(L):return sorted(abs(i-j) for i,j in edges(L))
    hist=spans(Q)
    def options():
        for layers in ([(0,2)] if len(Q)==4 else [(i,) for i in range(len(Q)-1)]):
            for indices in product(range(4),repeat=2*len(layers)):
                z=[q.copy() for q in Q];steps=[]
                for l,i,j in zip(layers,indices[::2],indices[1::2]):
                    z[l][i],z[l+1][j]=z[l+1][j],z[l][i]
                    steps.append([l,i,l+1,j])
                yield sum(abs(a-b) for a,b in zip(hist,spans(z))),z,steps
    cost,swap,steps=min(options())
    assert sorted(sum(swap,[]))==sorted(sum(Q,[]))
    common=set(map(frozenset,Q))&set(map(frozenset,swap))
    assert len(common)==int(len(Q)==3)
    assert len(E-edges(swap))==4*len(steps)
    return dict(Jrev=rev,Jswap=swap,span_L1=cost,swaps=steps,shared_layers=len(common),shared_edges=len(E&edges(swap)))
def offers():
    assert sha(OOF)==OOF_PIN
    data=read(OOF)
    table={}
    for k,row in data.items():
        for n,rec in enumerate(row['candidates'],1):
            assert n==rec['slot'] and row['fold'] in ('fold1','fold2','fold3')
            rings=rec['candidate']['rings']
            assert all(row['seq'][i]=='G' for i in sum(rings,[]))
            table[k,n]=create(rings)
    assert len(table)==44 and len(data)==12 and sum(len(d['Jrev'])==4 for d in table.values())==4
    return table
def selected():
    # No geometry or annotation inputs. One preselected slot can be shared by multiple rules.
    x=read(SEL)
    assert x['seed']==SEED and x['oof_sha']==OOF_PIN and x['runlist_sha']==SEQ_PIN
    assert x['selection_endpoint']=='polished' and x['raw_slot']=='same_as_polished'
    allj=offers();plan={}
    for k,d in x['targets'].items():
        chosen=d['selected']
        assert set(chosen)==set(RULES) and chosen[RULES[0]]==int(k!='8FYH')
        assert chosen[RULES[2]] in (0,None,chosen[RULES[1]])
        for n in sorted({n for n in chosen.values() if n}):plan[k,n]=allj[k,n]
    assert 11<=len(plan)<=22 and len({k for k,n in plan})==11
    return plan
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    table=offers()
    p=D/'all_oof_js.json'
    content=[dict(id=k,slot=n,**v) for (k,n),v in table.items()]
    with p.open('x') as h:json.dump(content,h,sort_keys=True,indent=1);h.write('\n')
    print('PASS',len(table),sha(p))
