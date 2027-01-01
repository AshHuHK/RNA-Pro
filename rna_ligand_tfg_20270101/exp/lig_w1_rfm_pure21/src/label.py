"""First-model public RNA labels freshly computed on primary unmodified, resolved bases."""
import os,sys,tempfile,io,contextlib,json,hashlib,traceback,collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from offline import W,deny_network,guard
import gemmi
from position import match_positions
from Bio.PDB import MMCIFIO
V=W.parents[2]/'work_rfmcofold_nc_bench_20261227/vendor'
sys.path[:0]=[str(V/'site'),str(V/'fr3d-python')]
from rnapolis.parser import read_3d_structure
from rnapolis.annotator import extract_base_interactions
from fr3d.cif.reader import Cif
from fr3d.classifiers.NA_pairwise_interactions import annotate_nt_nt_in_structure
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
ROOT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
DEST=W/'prep/labels'
atoms={'A':'N9 C8 N7 C5 C6 N6 N1 C2 N3 C4','C':'N1 C2 O2 N3 C4 N4 C5 C6','G':'N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4','U':'N1 C2 O2 N3 C4 O4 C5 C6'}
def dump(x):return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'))
def extract(r,f):
    k=r['id'];source=(ROOT/(k+'.cif')).read_bytes()
    assert hashlib.sha256(source).hexdigest()==r['sha_cif'] and r['ordinal1']<='2021-09-29'
    b=gemmi.cif.read_string(source).sole_block()
    assert [v for i,v in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if i=='1']==[r['ordinal1']]
    seq=r['seq'];lookup,diag=match_positions(r,b);assert len(lookup)==len(seq)
    off={chr(65+i):sum(map(len,seq[:i])) for i in range(len(seq))}
    chosen={};seen=collections.defaultdict(set)
    for row in b.find('_atom_site.','label_asym_id label_seq_id label_atom_id label_comp_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'.split()):
        if row[10]!='1':continue
        ch,n,a,c,el,alt,o,v,w,z,m=map(gemmi.cif.as_string,row)
        if m!='1' or ch not in lookup or el in ('H','D') or not n or float(o)<=0:continue
        j,map_i=lookup[ch]
        if int(n) not in map_i:continue
        i=map_i[int(n)]
        assert 1<=i<=len(seq[j]),(k,ch,i)
        if c not in atoms or seq[j][i-1]!=c:continue
        tag=j,i,a
        priority=(float(o),int(alt in ('','A')))
        if tag not in chosen or priority>chosen[tag][0]:chosen[tag]=(priority,(el,v,w,z))
        seen[j,i].add(a)
    cols='group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'.split()
    records=[];good=[]
    for j,s in enumerate(seq):
        for i,c in enumerate(s,1):
            if c in atoms and set(atoms[c].split())<=seen[j,i]:good.append(off[chr(j+65)]+i-1)
    for (j,i,n),(_,q) in sorted(chosen.items()):
        el,v,w,z=q; c=seq[j][i-1];a=chr(j+65)
        records.append(['ATOM',len(records)+1,el,n,'.',c,a,j+1,i,'?',v,w,z,1,0,i,c,a,n,1])
    assert len(records)>0,(k,'empty')
    blk={'data_':'RNA',**{'_atom_site.'+key:list(map(str,vals)) for key,vals in zip(cols,zip(*records,strict=True),strict=True)}}
    blk.update({'_entity_poly.entity_id':[str(i+1) for i in range(len(seq))],'_entity_poly.type':['polyribonucleotide']*len(seq),'_entity_poly.pdbx_seq_one_letter_code_can':seq})
    w=MMCIFIO();w.set_dict(blk);w.save(f);f.flush();f.seek(0)
    modes={'fr':set(),'rna':set()}
    def add(t,c,i,d,j,label):
        if len(label)!=3 or label[0].lower() not in 'ct' or any(x not in 'WHS' for x in label[1:].upper()):return
        a,b=off[c]+int(i)-1,off[d]+int(j)-1
        if a==b or a not in good or b not in good:return
        v=label[0].lower()+label[1:].upper()
        modes[t].add((a,b,v) if a<b else (b,a,v[0]+v[2]+v[1]))
    y=extract_base_interactions(read_3d_structure(f,nucleic_acid_only=True))
    for e in y.base_pairs:
        u,v=[getattr(q,'label',None) or q.auth for q in (e.nt1,e.nt2)]
        add('rna',u.chain,u.number,v.chain,v.number,str(getattr(e.lw,'value',e.lw)))
    f.seek(0)
    z=annotate_nt_nt_in_structure(Cif(f).structure(),categories={'basepair':[]})[0]
    for label,pairs in z.items():
        for a,b,*_ in pairs:
            u,v=a.split('|'),b.split('|')
            add('fr',u[2],u[4],v[2],v[4],label)
    modes['joint']=modes['rna']&modes['fr']
    return dict(id=k,sha=r['sha_cif'],valid=good,positions=diag,n_atoms=len(records),**{m:sorted(z) for m,z in modes.items()})
def init():
    deny_network()
def run(r):
    k=r['id'];p=DEST/(k+'.json')
    if p.exists():
        assert json.loads(p.read_bytes())['sha']==r['sha_cif']
        return k,'cached'
    try:
        with tempfile.NamedTemporaryFile('w+',dir=W/'runtime',suffix='.cif') as f,contextlib.redirect_stdout(io.StringIO()):
            z=extract(r,f)
        with p.open('x') as f:print(dump(z),file=f)
        return k,(len(z['valid']),len(z['fr']),len(z['rna']),len(z['joint']))
    except Exception:return k,traceback.format_exc()
if __name__=='__main__':
    assert not (W/'prep/SHA256SUMS').exists()
    roster=list(map(json.loads,(W/'prep/ids.jsonl').open()))
    assert len(roster)==712
    DEST.mkdir(exist_ok=True)
    guard([ROOT/(v['id']+'.cif') for v in roster],[V])
    if 'test' in sys.argv:roster=roster[:10]
    with ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
        for k,r in pool.map(run,roster):print(k,r,flush=True)
    assert all((DEST/(r['id']+'.json')).is_file() for r in roster)
