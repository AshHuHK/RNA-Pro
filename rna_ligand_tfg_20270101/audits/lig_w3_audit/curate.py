"""Independent date-first assessment and complete assembly inventory."""
from tools55 import *
import mmap
def words(s):return {s[i:i+20] for i in range(len(s)-19)}
roots=dict(w0=[r['seq'] for r in read(checkp(B43/'w0_inputs.tsv','c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'))],
         confirm4=[r['seq'] for r in read(checkp(C/'confirm_inputs.tsv','84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'))])
for z in map(json.loads,checkp(W/'prep/ids.jsonl','80017bc1e086a46ded6b1f6f1b9d28f0222317b4127338329144c9a4933dc09c').read_text().splitlines()):
    roots.setdefault(z['split'],[]).extend(z['seq'])
ref={name:set.union(*map(words,seqs)) for name,seqs in roots.items()}
hist={r['pdb']:r for r in read(checkp(B43/'screen.tsv','50924baf66bd79fb45278145a3be8caba084c7324681cb8219fdd24bb84b90ea'))}
ccd=Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif'
@lru_cache(None)
def elementmap(code):
    with ccd.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
        i=mm.find(b'\ndata_'+code.encode()+b'\n')+1;assert i>0
        b=gemmi.cif.read_string(mm[i:mm.find(b'\ndata_',i)]).sole_block()
    return {n:e.upper() for n,e in rows(b,'chem_comp_atom','atom_id type_symbol') if e not in ('H','D')}
def lattice(b,raw,poly,target,order,ops):
    st=gemmi.make_structure_from_block(b)
    a=np.array(st.cell.frac.mat);o=np.array(st.cell.orth.mat)
    cutoff=4.5;f=target@a.T;pad=cutoff*np.linalg.norm(a,axis=1)+1e-6
    result=[]
    for h in poly:
        xyz=np.asarray([t[0] for t in raw[h].values()])
        if not len(xyz):continue
        assembly=[xyz@ops[tag][0].T+ops[tag][1] for chain,tag in order if h==chain]
        mobile=xyz@a.T
        for op in st.find_spacegroup().operations():
            z=(mobile@np.asarray(op.rot).T+np.asarray(op.tran))/op.DEN
            lo=np.ceil(f.min(0)-pad-z.max(0)).astype(int);hi=np.floor(f.max(0)+pad-z.min(0)).astype(int)
            for shift in itertools.product(*[range(i,j+1) for i,j in zip(lo,hi)]):
                mate=(z+shift)@o.T
                if any(np.max(abs(mate-q))<.005 for q in assembly):continue
                dist=cdist(target,mate)
                if dist.min()<=cutoff:result.append([h,op.triplet(),shift,int((dist<=4.5).sum()),int((dist<=3.5).sum()),float(dist.min())])
    return result
def examine(k,ligand):
    b,h,day=structure(k);ent,pol,chem=composition(b);order,ops=assembly(b)
    r,p,l=copies(b,ligand);assert len(r)>=1 and len(l)>=1
    n=sum(len(s) for a,j,s in r+p)
    mods=[(e,i,c) for e,i,c in rows(b,'entity_poly_seq','entity_id num mon_id') if e in pol and not (c in ('A','C','G','U') if pol[e][0]=='polyribonucleotide' else c in 'ALA GLU HIS ASP ILE PRO PHE CYS TRP GLY VAL MET TYR GLN THR ARG ASN SER LEU LYS'.split())]
    cov=[t for t in rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr2_label_asym_id ptnr2_label_comp_id') if t[0].startswith('covale')]
    reject=[]
    if n>350:reject.append('over350')
    if mods:reject.append('nonstandard')
    if cov:reject.append('covalent')
    seqs=[s for _,_,s in r];common=set.union(*map(words,seqs))
    overlaps={name:len(common&w) for name,w in ref.items()}
    if overlaps['w0'] or overlaps['confirm4'] or any(s in roots['w0']+roots['confirm4'] for s in seqs):reject.append('overlap')
    q=dict(id=k,ccd=ligand,release=day,sha=h,total=n,rna=[(a,o,len(s)) for a,o,s in r],protein=[(a,o,len(s)) for a,o,s in p],lig=l,mods=mods,cov=cov,
       pre_exact=hist.get(k,{}).get('Pre_exact'),pre_shared=hist.get(k,{}).get('Pre_shared20'),**overlaps,
       other=[(h,t,chem[ent[h]]) for h,t in order if ent[h] in chem and chem[ent[h]] not in ('HOH',ligand)])
    if n>350:return dict(**q,eligible=False,reasons=reject),None
    raw,extras=atomdata(b)
    seen=[];links=[];cyclic=[]
    for a,j,s in r:
        y=raw[a];seen.append([i for i in range(1,len(s)+1) if (i,"C1'") in y])
        if (len(s),"O3'") in y and (1,'P') in y and math.dist(y[len(s),"O3'"][0],y[1,'P'][0])<2:cyclic.append(a)
        for i in range(1,len(s)):
            if (i,"O3'") in y and (i+1,'P') in y:links.append(math.dist(y[i,"O3'"][0],y[i+1,'P'][0]))
    if cyclic:reject.append('cyclic_rna')
    if any(not 1.3<=x<=2 for x in links):reject.append('reference_link')
    for a,j,s in l:
        if {n:u[2] for (_,n),u in raw[a].items()}!=elementmap(s) or extras[a]:reject.append('CCD_or_occupancy')
    contacts=[]
    for entry in l:
        x=np.array(list(place(raw,ops,entry).values()));rna=set();pro=set();details=[]
        for copy in r+p:
            y=place(raw,ops,copy);d=cdist(x,list(y.values()));names=list(y)
            details.append(dict(chain=copy[:2],dmin=float(d.min()),pairs45=int((d<=4.5).sum()),pairs6=int((d<6).sum())))
            for z,(_,atom) in zip(d.min(0),names):
                if z<=10 and atom in ("C1'",'CA'):(rna if copy in r else pro).add((copy[:2],names.index((_,atom))))
        if sum(t['pairs6'] for t in details[:len(r)])==0:reject.append('no_RNA_contact')
        contacts.append(dict(ligand=entry[:2],C1=len(rna),CA=len(pro),pairs=details,mates=lattice(b,raw,[a for a,e in ent.items() if e in pol],x,order,ops)))
    flags=[]
    if min(t['C1'] for t in contacts)<3:flags.append('RNA_frame_insufficient')
    if any(t['mates'] for t in contacts):flags.append('lattice_45')
    if int(q.get('pre_exact') or 0):flags.append('identical_pre')
    if overlaps['train'] or overlaps['dev']:flags.append('RFM_overlap')
    q.update(observed=seen,cyclic=cyclic,links_checked=len(links),contacts=contacts,expected_atoms=len(elementmap(ligand)),observed_atoms=[len(raw[a]) for a,j,key in l],
          flags=flags,eligible=not reject,reasons=sorted(set(reject)))
    return q,dict(id=k,seq=','.join(seqs),protein=','.join(s for a,b,s in p),ccd=ligand,n_lig=len(l))
def main():
    checkp(ccd,'bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5')
    eligible=[];allrows=[]
    for k,name in IDS.items():
        q,r=examine(k,name);allrows.append(q)
        if q['eligible']:eligible.append(r)
        print(k,q['release'],q['total'],q['eligible'],q['reasons'],q.get('flags'),q.get('observed_atoms'),q.get('expected_atoms'),
              [(s['C1'],s['CA'],sum(v[3] for v in s['mates'])) for s in q.get('contacts',[])],q['w0'],q['confirm4'],q['train'])
    table(D/'audit.tsv',allrows);put(D/'audit.json',allrows);table(D/'eligible.tsv',eligible)
if __name__=='__main__':main()
