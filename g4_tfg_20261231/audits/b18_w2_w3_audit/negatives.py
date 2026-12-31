"""Separate CPU reference reader. No imports from the generation or ranking runners."""
import os,sys,json,hashlib,re,csv
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
import numpy as np
D=Path(__file__).resolve().parent;T=D.parents[1];B3=D.parent/'b03_panel_audit'
sys.path.insert(0,str(B3))
from census import sha,tsv,table,read_date,coords,seqhash,split,CUR
import geom
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
CACHE=CUR/'cache'
ROSTER=('9L6X_B','8K30_A','6XJQ_A','2HW8_B','1I6U_C','6D12_C','1YKV_B','2D6F_E','1J2B_C','3AM1_B','3ADD_C','4L81_A','4OQU_A')
REQUIRED={"C1'","N1","C2","N3","C4","C5","C6"}
CAN={'AU','UA','CG','GC','UG','GU'}
def scan(x,seq):
    gs=[i for i,b in enumerate(seq) if b=='G']
    assert all((i,a) in x for a in geom.BASE+['N2'] for i in gs)
    contacts=[(i,j) for i in gs for j in gs if i!=j and geom.hg(x,i,j)]
    cycles=geom.cycles(x,gs)
    def canon(q):return min(tuple(q[i:]+q[:i]) for i in range(4))
    assert len(set(map(canon,cycles)))==len(cycles)
    adj=defaultdict(set)
    for i,j in contacts:adj[i].add(j)
    alternative={(i,j,k,l) for i in gs for j in adj[i] if j>i for k in adj[j] if k>i
                 for l in adj[k] if l>i and j!=l and i in adj[l]}
    assert alternative==set(map(canon,cycles))
    planes=[geom.plane(x,q)[2] for q in cycles]
    valid=[q for q,h in zip(cycles,planes) if h<=.65]
    stacks=[[a,b] for a,b in combinations(valid,2) if not set(a)&set(b) and geom.stack(x,a,b)['ok']]
    return dict(gg=len(contacts),cycles=len(cycles),valid_rings=len(valid),paths=len(stacks),contacts=contacts,oriented_cycles=cycles,planes=planes,stacks=stacks)
def cache_ref(k,seq,src,roster):
    pdb,chain=k.split('_')
    cif=CACHE/(pdb+'.cif.gz');fr=CACHE/(pdb+'.pairs.tsv')
    for p in (cif,fr):assert sha(p)==src[p.name]
    b,release=read_date(cif,pdb)
    assert release==roster['ordinal1'] and split(release)==roster['panel'] and release<='2025-06-30'
    s,=[''.join(r.str(1).split()) for r in b.find('_entity_poly.',['pdbx_strand_id','pdbx_seq_one_letter_code_can','type'])
        if chain in map(str.strip,r.str(0).split(',')) and r.str(2)=='polyribonucleotide']
    assert seq==s and seqhash(seq)==roster['seq_sha'] and set(seq)<=set('AGCU')
    x,ids=coords(b,chain)
    assert all(isinstance(i,int) and 0<=i<len(seq) for i in ids)
    tags='pdbx_PDB_model_num auth_asym_id auth_seq_id pdbx_PDB_ins_code auth_comp_id label_seq_id occupancy label_atom_id'
    lookup={};mod=set();names=defaultdict(set)
    for r in b.find('_atom_site.',tags.split()):
        if r[0]!='1' or r[1]!=chain or not r[5].isdigit() or float(r[6])<=0:continue
        i=int(r[5])-1
        if r[4] not in {'A','G','C','U'}:mod.add(i);continue
        assert r[4]==seq[i]
        key=r.str(2),r.str(3),r.str(4)
        assert lookup.setdefault(key,i)==i
        names[i].add(r.str(7))
    obs={i for i,q in names.items() if REQUIRED<=q}-mod
    assert all(i in obs for i,c in enumerate(s) if c=='G')
    seen=set()
    for line in fr.read_text().splitlines():
        if not line.strip():continue
        a,t,b=line.split()[:3]
        if not re.fullmatch('[ct][WHS][WHS]',t):continue
        u,v=a.split('|'),b.split('|')
        if not all(5<=len(x)<=8 and x[:3]==[pdb,'1',chain] and x[3] in {'A','G','C','U'} for x in [u,v]):continue
        i,j=[lookup[(x[4],x[7] if len(x)>7 else '',x[3])] for x in [u,v]]
        if i in obs and j in obs:seen.add((i,t,j))
    assert all((j,t[0]+t[2]+t[1],i) in seen for i,t,j in seen)
    assert not any(t=='cWH' and seq[i]==seq[j]=='G' for i,t,j in seen)
    gold=sorted([i,j] for i,t,j in seen if i<j and t=='cWW' and seq[i]+seq[j] in CAN)
    geo=geom.cww(x,seq,obs)
    check=scan(x,seq)
    c1=[i for i in range(len(seq)) if (i,"C1'") in x]
    return x,dict(id=k,ordinal1=release,panel=roster['panel'],cluster=roster['cluster'],sequence=seq,seq_sha=seqhash(seq),
       length=len(s),n_G=s.count('G'),n_c1=len(c1),missing_c1=sorted(set(range(len(seq)))-set(c1)),
       n_observed=len(obs),modified=sorted(mod),observed=sorted(obs),n_pairs=len(seen)//2,n_cww=len(gold),
       cww=gold,cww_geo=geo,cif_sha=src[cif.name],fr_sha=src[fr.name],**check)
def prepare():
    assert sha(B3/'controls.tsv')=='2f6298e5feacc17dbb8ecea8da9c15fa5d5a20922ecebdbe6086c04554a8dff8'
    assert sha(CUR/'confirmed_zero.tsv')=='63c421f6ee6c65d047502ec13b7f09812b6a53f1d4d78e343b14a77eb51d7048'
    assert sha(CUR/'sources.tsv')=='ee7e250d8bfd9410a3bfbb3f382817184b0360ca016e04e40f72156562a08571'
    source={r['name']:r['sha256'] for r in tsv(CUR/'sources.tsv')}
    data={r['id']:r for r in tsv(CUR/'confirmed_zero.tsv')}
    targets={r['id']:r for r in tsv(B3/'controls.tsv') if r['result']=='both_without_intrachain_GG_cWH'}
    assert len(targets)==19 and data.keys()==targets.keys()
    seqs={k:data[k]['sequence'] for k in ROSTER}
    rep={s:k for k,s in seqs.items()}
    assert len(rep)==len(ROSTER)==13
    refs={}
    for k,d in data.items():
        seq=d['sequence']
        x,r=cache_ref(k,seq,source,targets[k]);r.update(rep=rep[seq])
        assert r['n_pairs']==int(d['pairs']) and r['n_G']==int(d['observed_G'])
        assert r['cluster']==d['cluster18_id'] and r['panel']==targets[r['rep']]['panel']
        assert d['fr3d_GG_cWH']==d['agy_GG_cWH']=='0'
        print(k,r['rep'],r['panel'],r['length'],r['n_c1'],r['modified'],r['n_cww'],r['gg'],r['cycles'])
        refs[k]=x,r
    rows=[v[1] for v in refs.values()]
    assert sum(r['n_G'] for r in rows)==460 and sum(r['n_pairs'] for r in rows)==466
    for split_name,expected in [('Pre21',(13,10,9)),('Post21',(6,3,3))]:
        q=[r for r in rows if r['panel']==split_name]
        assert (len(q),len(set(r['rep'] for r in q)),len(set(r['cluster'] for r in q)))==expected
    rdir=D/'references';rdir.mkdir()
    for k,(x,r) in refs.items():
        keys=sorted(x)
        np.savez(rdir/(k+'.npz'),token=[i for i,a in keys],atom_name=[a for i,a in keys],xyz=np.array([x[j] for j in keys]))
    table(D/'w3_reference.tsv',rows)
    (rdir/'index.json').write_text(json.dumps({r['id']:r for r in rows},indent=1,allow_nan=False)+'\n')
    table(D/'w3_sequences.tsv',[dict(id=k,sequence=seqs[k],sha256=seqhash(seqs[k])) for k in ROSTER])
    print(sha(D/'w3_sequences.tsv'))
if __name__=='__main__':prepare()
