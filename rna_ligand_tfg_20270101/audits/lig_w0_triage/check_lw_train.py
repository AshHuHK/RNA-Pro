"""One isolated pre-cutoff historical training hairpin to exercise both parsers. Not a W0 observation."""
from lig_eval_core import *
control='1A60'
p=next(z for z in read(D/'pure_candidates.tsv') if z['id']==control and z['split']=='train')
assert p['context']=='pure_mono' and p['ordinal1']<'2021-09-30'
r=(T.parent/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222/data/omni_temporal_train.jsonl').read_text().splitlines()[int(p['row'])-1]
assert hashlib.sha256(r.encode()).hexdigest()==p['sha_line']
seq=json.loads(r)['sequences'][0]
path=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(control+'.cif')
b=gemmi.cif.read_file(str(path)).sole_block()
assert [v for i,v in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if i=='1']==[p['ordinal1']]
xx={}
for z in b.find('_atom_site.','label_asym_id label_seq_id label_atom_id label_comp_id type_symbol Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'.split()):
    a,i,n,c,e,x,y,v,m=map(gemmi.cif.as_string,z)
    if not i or e in ['D','H'] or m!='1':continue
    assert seq[int(i)-1]==c
    xx[int(i),n]=[float(x),float(y),float(v)]
print(dump(dict(id='PRE_'+control,seq=seq,xyz=[[i,n,v] for (i,n),v in sorted(xx.items())])))
