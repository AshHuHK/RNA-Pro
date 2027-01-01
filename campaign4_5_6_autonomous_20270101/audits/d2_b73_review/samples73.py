"""Compact historical assembly audit. No inference, native contact training, or model input export."""
from screen73 import *
from scipy.spatial.distance import cdist
import itertools
check(U/'lig_w3_audit/tools55.py','7190fc53f09c89e38d87de9dee8f99eec064509b8a01052e77dea02fdcce475d')
sys.path.insert(0,str(U/'lig_w3_audit'))
import tools55 as xt
assert xt.D==U/'lig_w3_audit'
chem=load(D/'chem.json')
def view(k):
    b=cif(k);ent,pol,other=xt.composition(b)
    chains,ops=xt.assembly(b)
    r=[];p=[];l=[]
    for a,op in chains:
        e=ent[a]
        if e in pol:
            typ,s=pol[e];assert typ in ('polyribonucleotide','polypeptide(L)')
            (r if typ=='polyribonucleotide' else p).append((a,op,s))
        elif other.get(e) in chem and chem[other[e]]['ok']:l.append((a,op,other[e]))
    return b,ent,r,p,l,ops
def prepare(t):
    stop();k=t['id']
    d={j:t[j] for j in ['id','group','method','res','release','sha']}
    potential=[c for c in t['ccd'] if chem[c]['ok']]
    if not potential:return dict(d,reason='chemical'),[]
    check(path(k),t['sha'])
    try:b,ent,r,p,l,ops=view(k)
    except (ValueError,AssertionError,KeyError) as e:return dict(d,reason='assembly_1'),[]
    if not r or not l:return dict(d,reason='no_pair_in_1'),[]
    if (t['group']=='pure')==bool(p):return dict(d,reason='mixed_assembly'),[]
    er={ent[a] for a,o,s in r}
    mods=sorted(set(m for e,m in cat(b,'entity_poly_seq','entity_id mon_id') if e in er)-set('ACGU'))
    conn=[(a,c) for tag,a,c in cat(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr2_label_asym_id') if tag.startswith('cov')]
    cov=set(itertools.chain.from_iterable(conn))
    title=' '.join(' '.join(q.split()) for q, in cat(b,'struct','title'))
    d.update(n_rna=len(r),n_prot=len(p),n_lig=len(l),mods=mods,entities=len(er),org=potential)
    raw,partial=xt.atomdata(b)
    if any(ch not in raw for ch,j,s in r+l+p):return dict(d,reason='empty_asym'),[]
    seqs=[s for ch,j,s in r]
    c1=[];rc=[];pc=[];unseen=bad=0
    for a,o,s in r:
        xy=xt.place(raw,ops,(a,o,s));rc.extend(xy.values())
        fail=[i for i in range(1,len(s)+1) if (i,"C1'") not in xy]
        unseen+=len(fail)
        c1.extend(xy[i,"C1'"] for i in range(1,len(s)+1) if i not in fail)
        for i in range(1,len(s)):
            if i in fail or i+1 in fail:continue
            if (i,"O3'") not in xy or (i+1,'P') not in xy or not 1.30<=math.dist(xy[i,"O3'"],xy[i+1,'P'])<=2.:bad+=1
        if (len(s),"O3'") in xy and (1,'P') in xy and math.dist(xy[len(s),"O3'"],xy[1,'P'])<2.:bad+=1
    for spec in p:pc.extend(xt.place(raw,ops,spec).values())
    if not c1 or not rc:return dict(d,reason='no_rna_frame'),[]
    d.update(missing=unseen,badlinks=bad)
    rna_flags=[]
    if mods or any(set(s)-set('ACGU') for s in seqs):rna_flags.append('mods')
    if any(a in cov for a,o,s in r):rna_flags.append('RNA_cov')
    if bad:rna_flags.append('links')
    if unseen:rna_flags.append('missing_C1')
    if t['method']!='X-RAY DIFFRACTION' or not t['res'] or float(t['res'])>3:rna_flags.append('method_or_res')
    h=[]
    for a,o,key in l:
        x=np.asarray(list(xt.place(raw,ops,(a,o,key)).values()))
        elements={n:e for (i,n),(v,c,e) in raw[a].items()}
        ligand=[]
        if a in cov:ligand.append('declared_cov')
        if elements!=chem[key]['atoms'] or len(x)!=len(elements) or partial[a]:ligand.append('mask_or_occ')
        dist=cdist(x,rc)
        rn=int((dist<4.5).sum());pro=0;minp=1000.
        if pc:
            xp=cdist(x,pc);pro=int((xp<4.5).sum());minp=float(xp.min())
        if min(float(dist.min()),minp)<1.9:ligand.append('possible_covalent')
        if not rn:ligand.append('no_direct_RNA')
        if (cdist(x,c1).min(0)<=10).sum()<3:ligand.append('frame_lt3')
        flags=rna_flags+ligand
        h.append(dict(id=k,group=t['group'],ccd=key,asym=a,op=o,fail=flags,chem_ok=not ligand,
                      strict=not flags,direct=bool(rn),protein_dominant=pro>rn,modified=bool(mods),n_RNA=len(r),
                      min_RNA=float(dist.min()),n45_R=rn,n45_P=pro,short=min(map(len,seqs))<20))
    d.update(reason='assayed',title=title,strict=all(q['strict'] for q in h),clipped=any(q['strict'] for q in h),any_chem=any(q['chem_ok'] for q in h),
             all_chem=all(q['chem_ok'] for q in h),any_rna=any(q['direct'] for q in h),all_rna=all(q['direct'] for q in h))
    # Keep normalized sequence only in RAM for split checks.
    return d,h
if __name__=='__main__':
    r=load(D/'metadata.json')
    with ProcessPoolExecutor(4) as p:out=list(p.map(prepare,r,chunksize=8))
    items=[q for q,h in out];detail=[a for q,h in out for a in h]
    for g in ('pure','rnp'):
        t=[a for a in items if a['group']==g]
        print(g,collections.Counter(a['reason'] for a in t),{j:sum(bool(a.get(j)) for a in t) for j in ('any_rna','all_rna','any_chem','all_chem','clipped','strict')})
    put(D/'assemblies.json',items);put(D/'copies.json',detail);table(D/'copies.tsv',detail)
