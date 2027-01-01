"""Offline dual annotation. Only a single RNA A with original label_seq_id. No benchmark imports."""
import csv,os,sys,json,tempfile,contextlib
from pathlib import Path
D=Path(__file__).resolve().parent
V=D.parents[2]/'work_rfmcofold_nc_bench_20261227/vendor'
sys.path[:0]=list(map(str,[V/'site',V/'fr3d-python']))
from rnapolis.parser import read_3d_structure
from rnapolis.annotator import extract_base_interactions
from fr3d.cif.reader import Cif
from fr3d.classifiers.NA_pairwise_interactions import annotate_nt_nt_in_structure
from Bio.PDB import MMCIFIO
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
def emit(s,x,f):
    cols=('group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num').split()
    rows=[]
    for ix,(i,n,p) in enumerate(sorted(x),1):
        c=s[i-1]
        rows.append(['ATOM',ix,n[0],n,'.',c,'A',1,i,'?',*(format(v,'.9g') for v in p),1,0,i,c,'A',n,1])
    out={'data_':'RNA',**{'_atom_site.'+key:list(map(str,vals)) for key,vals in zip(cols,zip(*rows,strict=True),strict=True)}}
    out.update({'_entity_poly.entity_id':['1'],'_entity_poly.type':['polyribonucleotide'],'_entity_poly.pdbx_seq_one_letter_code_can':[s]})
    w=MMCIFIO();w.set_dict(out);w.save(f);f.flush();f.seek(0)
def annotate(arg):
    seq=arg['seq'];n=len(seq)
    modes={'rna':set(),'fr':set()}
    def add(k,i,j,label):
        if len(label)!=3 or label[0].lower() not in 'ct' or any(s not in 'WHS' for s in label[1:].upper()):return
        assert 1<=i<=n and 1<=j<=n
        if i==j:return
        v=label[0].lower()+label[1:].upper()
        modes[k].add((i,j,v) if i<j else (j,i,v[0]+v[2]+v[1]))
    with tempfile.NamedTemporaryFile('w+',suffix='.cif',dir=os.environ['TMPDIR']) as f:
        emit(seq,arg['xyz'],f)
        y=extract_base_interactions(read_3d_structure(f,nucleic_acid_only=True))
        for pair in y.base_pairs:
            def pos(nt):
                a=getattr(nt,'label',None) or nt.auth
                assert a.chain=='A'
                return int(a.number)
            add('rna',pos(pair.nt1),pos(pair.nt2),str(getattr(pair.lw,'value',pair.lw)))
        f.seek(0)
        z=annotate_nt_nt_in_structure(Cif(f).structure(),categories={'basepair':[]})[0]
        for label,vals in z.items():
            for u,v,*_ in vals:
                a,b=u.split('|'),v.split('|')
                assert a[2]==b[2]=='A'
                add('fr',int(a[4]),int(b[4]),label)
    modes['joint']=modes['rna']&modes['fr']
    return {k:sorted(v) for k,v in modes.items()}
if __name__=='__main__':
    assert not (D/'SHA256SUMS').exists()
    for line in sys.stdin:
        obj=json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):ans=annotate(obj)
        print(json.dumps({'id':obj['id'],**ans}),flush=True)
