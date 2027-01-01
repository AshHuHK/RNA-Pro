"""Independent verification from logits, static mask positions, stored conformers and structural labels."""
from pathlib import Path
import sys
sys.path.insert(0,'../../audits/c6_w1_audit')
from common import *
from scipy.spatial.transform import Rotation
from fractions import Fraction
from collections import Counter
import gemmi
from statistics import mean
def distinct(s,n):return set(s[i:i+n] for i in range(len(s)+1-n))
def f1(x,y):
    a=set(x);b=set(y)
    return Fraction(2*len(a&b),len(a)+len(b)) if (a or b) else None
def dual(f):
    t=load(f)
    q=set(map(tuple,t['fr']))&set(map(tuple,t['rna']))
    assert q==set(map(tuple,t['joint']))
    return q
def rms(name,s,k,day,h,mode):
    xyz=arr(src('F',name,s)/'raw.npz' if mode=='raw' else dest('F',name,s)/'with_rollback.npz')
    q=xyz['atom_name']=="C1'"
    x=xyz['xyz'][0,q,:].astype(float)
    path=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(k+'.cif')
    b=gemmi.cif.read_file(str(check(path,h))).sole_block()
    assert [t for o,t in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if o=='1']==[day]
    y={}
    for a,n,i,model,occ,*coords in b.find('_atom_site.','label_asym_id label_atom_id label_seq_id pdbx_PDB_model_num occupancy Cartn_x Cartn_y Cartn_z'.split()):
        if a=='A' and gemmi.cif.as_string(n)=="C1'" and model=='1' and float(occ)>0:
            assert int(i) not in y
            y[int(i)]=list(map(float,coords))
    y=np.array([y[int(i)] for i in xyz['res_id'][q]]);x-=x.mean(0);y-=y.mean(0)
    r,_=Rotation.align_vectors(y,x)
    return float(np.sqrt(np.sum((r.apply(x)-y)**2)/len(x)))
records={z['name']:z for z in load(F/'inventory.json') if z['name']};S=E/'lig_w1_rfm_pure21'
c=load(S/'frozen/criteria.json')
assert sha(S/'frozen/model.pt')==c['model_sha']
old=arr(S/'blind_preds_w0/extension/8HB8.npz');new=arr(F/'blind/fb05.npz')
assert set(old)==set(new) and all(eq(x,new[k]) for k,x in old.items())
chains=[s.upper().replace('T','U') for row in (S/'prep/ids.jsonl').read_text().splitlines() for s in json.loads(row)['seq']]
kmers={n:set.union(*(distinct(x,n) for x in chains)) for n in (16,18,20)}
g=load(F/'geometry.json');inputs={r['name']:r['sequences'][0]['rnaSequence']['sequence'] for r in load(F/'foldbench_inputs.json')}
proof=[];all_scores=[];triggers=[]
for row in load(F/'per_target.json'):
    name=row['name'];k=row['id'];r=records[name];seq=inputs[name];n=len(seq)
    assert all(not distinct(seq,l).intersection(d) for l,d in kmers.items())
    p=arr(F/'blind'/(name+'.npz'));idx=np.triu_indices(n,k=1)
    assert p['seq_sha']==hashlib.sha256(seq.encode()).hexdigest() and p['model_sha']==c['model_sha']
    assert list(p['classes'])==c['classes'] and p['lw18'].shape==(n,n,18)
    mask=set(load(F/'masks'/(name+'.json'))['mask']['lw_ids'])
    assert mask==set(range(1,n+1))-({26,27} if k=='8HB8' else set())
    pred=set()
    for j,tag in enumerate(c['classes']):
        z=p['lw18'][:,:,j];th=c['thresholds']['cww' if j==0 else 'nc17']
        assert th==p['thresholds'][j]
        pred.update((int(i)+1,int(t)+1,tag) for i,t in zip(*np.where(np.triu(z>=th,1))))
    assert pred=={tuple(z[:3]) for z in load(F/'blind'/(name+'_calls.json'))['rfm']}
    ref=dual(F/'lw_calls'/('ref_'+name+'.json'));checkj=load(F/'J_2D_shuf'/(name+'.json'))
    real={(i,j) for i,j,t in pred if t=='cWW'}
    rr=checkj['real'];assert {(i,j) for i,j,t,v in rr}==real and len(rr)==len(real)
    assert all(float(p['cww'][i-1,j-1])==prob for i,j,t,prob in rr)
    for mode in ('exact','bucket'):
        z=checkj[mode];assert z['optimal']
        ed=z['edges'];other={(i,j) for i,j,t,v in ed if i<j and t=='cWW'}
        assert len(other)==len(real)==len(ed) and z['n_changed']==len(other-real)
        assert Counter(t for pair in real for t in pair)==Counter(t for pair in other for t in pair)
        def sp(i,j):return j-i if mode=='exact' else sum(j-i>=q for q in [4,8,16,32,64,128])
        assert Counter((sp(i,j),p) for i,j,t,p in rr)==Counter((sp(i,j),p) for i,j,t,p in ed)
        assert z['usable']==(mode=='exact' and 2*len(other-real)>=len(real))
    z=[u for u in g if u['name']==name];assert len(z)==6
    def group(w,tag):return {a for a in w if a[0] in mask and a[1] in mask and (a[-1]=='cWW')==(tag=='cww')}
    scores={t:f1(group(ref,t),group(pred,t)) for t in ['cww','nc17']}
    assert all(float(v)==row['rfm_'+tag] for tag,v in scores.items())
    rank=sorted(range(20270301,20270304),key=lambda s:(-load(src('F',name,s)/'raw_conf.json')['ranking_score'],s))
    assert rank[0]==row['seed']
    for item in z:
        seed=item['seed'];mode=item['mode'];t=dual(F/'lw_calls'/(item['node']+'.json'))
        assert rank[item['rank']-1]==seed
        assert abs(rms(name,seed,k,r['ordinal1'],r['cif'],mode)-item['c1'])<1.e-8
        vals={label:f1(group(ref,label),group(t,label)) for label in scores}
        if item['rank']==1:
            for tag,val in vals.items():assert (float(val) if val is not None else None)==row[('v2_' if mode=='raw' else 'v4_')+tag]
        gap=scores['cww']-vals['cww']
        all_scores.append(dict(id=k,name=name,seed=seed,rank=item['rank'],mode=mode,cww=float(vals['cww']),rfm_minus=float(gap),gt010=gap>Fraction(1,10)))
    trigger=row['trigger'];assert trigger==(row['joint_primary'] and row['J_usable'] and row['gt010'])
    if trigger:triggers.append(dict(id=k,name=name))
    proof.append(dict(id=k,name=name,L=n,valid=len(mask),n20=0,n18=0,n16=0,eligible_J=row['J_usable'],
        rfm_sha=sha(F/'blind'/(name+'.npz')),J_sha=sha(F/'J_2D_shuf'/(name+'.json')),threshold_hit=row['gt010'],trigger=trigger))
tab(F/'crosscheck.tsv',proof);tab(F/'seed_checks.tsv',all_scores)
put(F/'wave2.json',dict(gate='strict > 0.10',eligible=triggers,controls='J_2D_shuf',policy='discovery only',checks=proof))
for mode in ('raw','v4'):
    z=[r for r in g if r['mode']==mode]
    print(mode,len(z),sum(r['safe'] for r in z),{field:sum(r[field] for r in z) for field in ('nb15','nb20','link_bad','link_break','flipped','probe_clashes')})
print('8HB8 frozen matches all',len(old),'arrays. C1 RMSD checks',len(g),'16/18/20-mer hits 0. triggers',triggers)
print('raw+V4 gt010 by seed',sum(v['gt010'] for v in all_scores),'/',len(all_scores))
