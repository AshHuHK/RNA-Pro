"""Standalone W0 48 L0 only. Compare directly against pure chemistry functions."""
import os, csv, ast, sys, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
D=Path(__file__).resolve().parent
T=D.parents[2]
B=T/'audits/lig_w0_triage'
roster=T/'audits/lig_b43_review/w0_inputs.tsv'
source=B/'lig_eval_core.py'
pkg=D.parent/'pkg_hpolish_rna/hpolish_rna'
assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.cif','.pdb','.parquet','.mmcif'):raise PermissionError(p)
    if not p.is_relative_to(T):return
    if p in (source,B/'graphs.json',roster):return
    if p.is_relative_to(D) or p.is_relative_to(B/'runtime/pb') or p.is_relative_to(pkg):return
    if p.name in ('raw.npz','meta.json') and p.parent.name=='L0':
        if (p.parent.parent.name in ('20270101','20270102','20270103')
            and p.parents[2].name in rows
            and p.parents[3] in (T/'exp/lig_w0_v2/results',T/'exp/lig_w0_v1def/results')):return
    raise PermissionError(p)
sys.addaudithook(guard)
import numpy as np
from rdkit import Chem
import posebusters
from posebusters.tools.protein import get_atom_type_mask
from hpolish_rna import chemistry
assert sha(roster)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
assert sha(source)=='557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a'
fingerprint=sha(pkg/'chemistry.py')
F=np.float32
G=json.loads((B/'graphs.json').read_bytes())
rows={r['id']:r for r in csv.DictReader(roster.open(),delimiter='\t')}
selected='pts norm ds graph ligand stereo receptor engine pose'.split()
units=[n for n in ast.parse(source.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name in selected]
assert [n.name for n in units]==selected
exec(compile(ast.Module(body=units,type_ignores=[]),str(source),'exec'))
def compare(job):
    model,k,seed=job
    r=rows[k];ccd=r['ccd']
    orig=T/'exp'/('lig_w0_'+model)/'results'/k/str(seed)/'L0'
    raw=orig/'raw.npz'
    meta=json.loads((orig/'meta.json').read_bytes())
    assert sha(raw)==meta['raw_sha'] and not meta['n_mg']
    with np.load(raw,allow_pickle=False) as f:
        q=dict(f)
    xyz=q.pop('xyz')[0]
    n=meta['n_rna']
    ix={label:n+i for i,label in enumerate(q['atom_name'][n:])}
    ligpos=xyz[[ix[label] for label in G[ccd]['names']]]
    rna={(int(t)+1,str(a)):v for t,a,v in zip(q['token'][:n],q['atom_name'][:n],xyz[:n])}
    old,detail=pose(ccd,ligpos,rna,np.empty((0,3),np.float32),r['seq'])
    old.update(lig_stereo=detail['lig_stereo'],lig_ez=detail['lig_ez'])
    s=SimpleNamespace(xyz=xyz,n_rna=n,n_protein=0,n_ions=0,ligands=[(ccd,n,len(xyz))],**q)
    mols,check=chemistry.prepare_chemistry(s,pb='on')
    new=check(xyz)['copies'][0]
    changed=[field for field in old if old[field]!=new[field]]
    assert len(mols)==1 and new['pb_status']=='checked'
    print(model,k,seed,len(old),changed,flush=True)
    return dict(model=model,id=k,seed=seed,raw_sha=meta['raw_sha'],compared=len(old),changed=','.join(changed))
if __name__=='__main__':
    jobs=[(m,k,s) for k in rows for m in ('v2','v1def') for s in (20270101,20270102,20270103)]
    assert len(jobs)==48
    with ProcessPoolExecutor(max_workers=4) as ex:records=list(ex.map(compare,jobs))
    assert sha(pkg/'chemistry.py')==fingerprint
    with (D/'w0.tsv').open('x') as f:
        writer=csv.DictWriter(f,list(records[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(records)
    print('trajectories',len(records),'fields',sum(r['compared'] for r in records),'changed rows',sum(bool(r['changed']) for r in records),'sha',fingerprint)
    assert not any(r['changed'] for r in records)
