"""Assembly-1 and ligand integrity checks. Only eligibility summaries leave the curation process."""
from base69 import *
from scan import DROPS,BUFFER
import mmap
from scipy.spatial.distance import cdist
B55=U/'lig_w3_audit'
check(B55/'tools55.py','7190fc53f09c89e38d87de9dee8f99eec064509b8a01052e77dea02fdcce475d')
sys.path.insert(0,str(B55))
import tools55 as x
assert x.D==B55
lib=check(Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif','bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5')
@lru_cache(None)
def ccd(key):
    with lib.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        a=m.find(b'\ndata_'+key.encode()+b'\n')
        if a<0:return {}
        end=m.find(b'\ndata_',a+1)
        b=gemmi.cif.read_string(m[a+1:end if end!=-1 else None]).sole_block()
    assert b.name.upper()==key
    return {n:e.upper() for n,e in cat(b,'chem_comp_atom','atom_id type_symbol') if e not in ('H','D')}
def lattice(b,atoms,order,ops,target):
    st=gemmi.make_structure_from_block(b);sg=st.find_spacegroup()
    assert sg
    a=np.asarray(st.cell.frac.mat);o=np.asarray(st.cell.orth.mat)
    reg=target@a.T;pad=4.5*np.linalg.norm(a,axis=1)+1.e-5
    cuts=0
    for h,coords in atoms.items():
        inc=[coords@ops[op][0].T+ops[op][1] for ch,op in order if ch==h]
        for op in sg.operations():
            trial=((coords@a.T)@np.asarray(op.rot).T+np.asarray(op.tran))/op.DEN
            lo=np.ceil(reg.min(0)-pad-trial.max(0)).astype(int)
            hi=np.floor(reg.max(0)+pad-trial.min(0)).astype(int)
            for delta in itertools.product(*[range(i,j+1) for i,j in zip(lo,hi)]):
                mate=(trial+delta)@o.T
                if any(np.max(abs(mate-r))<.005 for r in inc):continue
                cuts+=int((cdist(target,mate)<=4.5).sum())
    return cuts
def examine(r):
    k=r['id'];stop();b=cif(k);check(path(k),r['sha'])
    assert cat(b,'exptl','method')==[('X-RAY DIFFRACTION',)]
    ent,pol,non=x.composition(b)
    d=dict(id=k,date=date(k),resolution=r['resolution'],mod=r['mod'],asm=r['asm'])
    try:order,ops=x.assembly(b)
    except (ValueError,AssertionError,KeyError):return dict(d,problem='assembly_unresolved')
    ra=[(a,j,pol[ent[a]][1]) for a,j in order if ent[a] in pol]
    la=[(a,j,non[ent[a]]) for a,j in order if non.get(ent[a]) and non[ent[a]] not in DROPS|BUFFER]
    other=[a for a,j in order if ent[a] not in pol and ent[a] not in non]
    assert all(pol[ent[h]][0]=='polyribonucleotide' for h,j,s in ra)
    con=[(a,c) for t,a,c in cat(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr2_label_asym_id') if t.startswith('coval')]
    linked={a for edge in con for a in edge}
    raw,partial=x.atomdata(b)
    d.update(nRNA=len(ra),rna=[a+'@'+j for a,j,s in ra],length=[len(s) for _,_,s in ra],other=other,
             organic=[s for a,j,s in la],covalent=[s for a,j,s in la if a in linked],rna_cov=bool(linked&{a for a,j,s in ra}))
    if not ra or not la or any(a not in raw for a,_,_ in ra+la):return dict(d,problem='assembly_atoms')
    atoms={h:np.array([p[0] for p in raw[h].values()]) for h,e in ent.items() if e in pol and raw[h]}
    res=[];c1=[];linkerr=[];chain=[]
    for a,j,s in ra:
        coord=x.place(raw,ops,(a,j,s))
        chain.extend(coord.values());c1.extend(v for (i,n),v in coord.items() if n=="C1'")
        missing=[i for i in range(1,len(s)+1) if (i,"C1'") not in coord]
        bad=0
        for i in range(1,len(s)):
            if (i,"O3'") in coord and (i+1,'P') in coord:
                bad+=int(not 1.3<=math.dist(coord[i,"O3'"],coord[i+1,'P'])<=2.)
            elif i not in missing and i+1 not in missing:bad+=1
        if (len(s),"O3'") in coord and (1,'P') in coord and math.dist(coord[len(s),"O3'"],coord[1,'P'])<2:bad+=1
        linkerr.append(bad);res.append(len(missing))
    d.update(badlinks=sum(linkerr),missingC1=sum(res),nonACGU=any(set(s)-set('ACGU') for _,_,s in ra))
    details=[]
    for a,j,key in la:
        expected=ccd(key);obs={atom:t[2] for (i,atom),t in raw[a].items()}
        v=np.array(list(x.place(raw,ops,(a,j,key)).values()))
        occ=[(int(float(o)==1.),al) for ch,el,o,al,model in cat(b,'atom_site','label_asym_id type_symbol occupancy label_alt_id pdbx_PDB_model_num') if ch==a and model=='1' and el not in ('H','D')]
        details.append(dict(ccd=key,raw=len(v),expected=len(expected),partial=len(partial[a]),
                 mask=obs==expected and len(v)==len(expected)==len(occ) and all(full and not alt for full,alt in occ),
                 carbon='C' in expected.values(),touch=int((cdist(chain,v)<=4.5).sum()),anchors=int((cdist(c1,v).min(1)<=10.).sum()) if c1 else 0,
                 mates=lattice(b,atoms,order,ops,v)))
    return dict(d,details=details,mates=sum(u['mates'] for u in details),
         mask=all(t['mask'] for t in details),carbon=all(t['carbon'] for t in details),frame=all(t['anchors']>=3 and t['touch']>0 for t in details))
if __name__=='__main__':
    result=[]
    for row in load(D/'assess.json'):
        r=examine(row)
        result.append(r)
    assert len(result)==139
    put(D/'assemblies.json',result);table(D/'assemblies.tsv',result)
    print(len(result),collections.Counter(z.get('problem','ok') for z in result))
