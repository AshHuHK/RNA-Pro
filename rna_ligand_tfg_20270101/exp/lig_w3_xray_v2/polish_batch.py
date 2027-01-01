"""Predictor-only adapter. No reference, no score, no rank and no Oracle label access."""
import os,sys,shutil,json,csv,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
T=D.parents[1]
UP=T/'audits'
B=UP/'lig_w0_triage'
W=D
INP=D/'xray_confirm_inputs.tsv'
def guard(event,args):
    if event!='open' or not isinstance(args[0],(bytes,str)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.cif','.mmcif','.pdb','.ent','.parquet'):raise PermissionError(p)
    if not p.is_relative_to(T):return
    if p in (INP,D/'graphs.json',B/'lig_eval_core.py',UP/'b06_p0_and_kernel_audit/ccd.json',
              UP/'b12_w1b_audit/ideal_signs.json'):return
    if p.is_relative_to(B/'runtime/pb'):return
    if p.is_relative_to(D/'results') and p.name in ('raw.npz','meta.json','SHA256SUMS'):return
    if p in (D/'PLAN.md',D/'cpu.sh',D/'frozen_utc.txt'):return
    if p.parent==D and p.suffix in ('.py','.sha256'):return
    if p.is_relative_to(D/'runtime') or p.is_relative_to(D/'poses'):return
    raise PermissionError(p)
sys.addaudithook(guard)
import blind_chem as c
import numpy as np
import hpolish_v3 as v30
import hpolish_v3_1 as v31
from rdkit import Chem
from functools import reduce
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
for f in ['upstream.sha256','physics.sha256','polish.sha256']:
    for line in (D/f).read_text().splitlines():
        h,path=line.split('  ',1)
        assert c.sha(D/path)==h
roster={r['id']:r for r in csv.DictReader(INP.open(),delimiter='\t')}

# Preserve the full PB dock tests. Build the receptor using all polymer chains,
# without any reference, missing residues or per-target assumptions.
def receptor(x,ions,seq):
    assert len(ions)==0
    rw=Chem.RWMol();conf=Chem.Conformer(len(x));conf.Set3D(True)
    for j,((chain,res,rn,name,el),v) in enumerate(sorted(x.items())):
        atom=Chem.Atom(el.capitalize());atom.SetNoImplicit(True)
        entry=Chem.AtomPDBResidueInfo()
        entry.SetName(name.ljust(4));entry.SetIsHeteroAtom(False);entry.SetResidueName(rn)
        entry.SetResidueNumber(res);entry.SetChainId(chain);atom.SetMonomerInfo(entry)
        assert rw.AddAtom(atom)==j
        conf.SetAtomPosition(j,v.astype(float))
    rw.AddConformer(conf,assignId=True);m=rw.GetMol();m.UpdatePropertyCache(strict=False)
    assert c.get_atom_type_mask(m,['hydrogens','organic_cofactors','inorganic_cofactors','waters'])==[True]*len(x)
    return m
c.receptor=receptor

def compute(src,meta,row,version):
    assert version in ('v30','v31')
    seq=row['seq'].replace(',','')
    chains=list(map(len,row['seq'].split(',')))
    nprot=meta['n_protein'];r=meta['n_rna'];lig=row['ccd']
    ncopy=int(row['n_lig'])
    assert c.sha(src)==meta['raw_sha'] and meta['n_lig']==ncopy*len(c.G[lig]['names'])
    with np.load(src,allow_pickle=False) as z:q=dict(z)
    for k,h in meta['atoms_sha'].items():assert hashlib.sha256(q[k].tobytes()).hexdigest()==h
    assert q['xyz'].shape==(1,meta['atoms'],3)
    order=list(range(r))
    mols=[];slices=[]
    for block in meta['chain_layout']:
        if block['kind']!='ligand':continue
        a,b=block['atoms']
        index={str(q['atom_name'][j]):j for j in range(a,b)}
        assert len(index)==b-a
        slices.append(slice(len(order),len(order)+b-a))
        order.extend(index[name] for name in c.G[lig]['names'])
        mols.append(c.graph(lig))
    order.extend(range(r,r+nprot))
    assert len(mols)==ncopy and sorted(order)==list(range(meta['atoms']))
    inv=np.argsort(order)
    tok,at,el=[q[k][order] for k in ('token','atom_name','element')]
    keys={j:(str(q['chain_id'][i]),int(q['res_id'][i]),str(q['res_name'][i]),str(q['atom_name'][i]),str(q['element'][i]))
          for j,i in enumerate(order) if i<r+nprot}
    assert len(set(keys.values()))==r+nprot
    def chem(x):
        polymer={k:x[j] for j,k in keys.items()}
        copies=[]
        for sl in slices:
            res,detail=c.pose(lig,x[sl],polymer,np.empty((0,3),np.float32),seq)
            res.update(lig_stereo=detail['lig_stereo'],lig_ez=detail['lig_ez'])
            copies.append(res)
        return dict(copies=copies,**{k:all(z[k] for z in copies) for k in ['stereo_ok','pb_pass','pb_complete']})
    args=(q['xyz'][0,order],seq,tok,at,el,c.BOND,c.IDEAL)
    if version=='v30':
        assert len(chains)==1 and nprot==0
        geom=v30.Geometry(*args,reduce(Chem.CombineMols,mols))
        a,b,info=v30.polish(geom,chem)
    else:
        geom=v31.Geometry(*args,mols,chain_lengths=chains,n_protein=nprot)
        a,b,info=v31.polish(geom,chem)
    info.update(raw_sha=meta['raw_sha'],version=version,copies=ncopy,n_protein=nprot,chain_lengths=chains,
                code_sha=c.sha(D/('hpolish_v3.py' if version=='v30' else 'hpolish_v3_1.py')))
    states={'fixed_budget':a[inv],'with_rollback':b[inv]}
    for x in states.values():
        assert x.dtype==np.float32 and np.isfinite(x).all()
        assert x[r:r+nprot].tobytes()==q['xyz'][0,r:r+nprot].tobytes()
    return q,states,info

def single(args):
    name,seed,version,repeat=args
    assert not any((T/f).exists() for f in ('STOP','PAUSE'))
    orig=D/'results'/name/seed/'L0'
    src=orig/'raw.npz'
    meta=c.load(orig/'meta.json')
    assert meta['name']==name and str(meta['seed'])==seed
    path=D/'poses'/name/seed/version
    if not repeat:path.mkdir(parents=True,exist_ok=True)
    q,states,info=compute(src,meta,roster[name],version)
    for k,x in states.items():
        p=path/(k+'.npz')
        if repeat or p.exists():
            with np.load(p,allow_pickle=False) as z:
                assert z['xyz'].tobytes()==x.tobytes()
                assert all(np.array_equal(z[t],q[t]) for t in q if t!='xyz')
        elif x.tobytes()==q['xyz'].tobytes():shutil.copyfile(src,p)
        else:
            with p.open('xb') as f:np.savez(f,**{**q,'xyz':x[None]})
        info[k+'_sha']=c.sha(p)
    assert not (info['skipped'] or info['rollback']) or info['with_rollback_sha']==info['raw_sha']
    out=path/'polish.json'
    text=json.dumps(info,sort_keys=True,allow_nan=False,default=lambda a:a.item())
    if repeat or out.exists():assert out.read_text()==text
    else:
        tmp=out.with_suffix('.partial')
        tmp.write_text(text)
        tmp.rename(out)
    return [name,seed,version,'exact' if repeat else 'done',info['skipped'],info['rollback'],info['why'],
            info['raw']['nb20'],info['fixed_budget']['nb20']]
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('partial','final','repeat')
    tasks=[]
    for name,row in roster.items():
        for seed in map(str,range(20270121,20270124)):
            if not (D/'results'/name/seed/'L0/SHA256SUMS').is_file():
                assert mode=='partial'
                continue
            for version in ('v31','v30'):
                if version=='v30' and (row['protein'] or ',' in row['seq']):continue
                if mode!='repeat' and (D/'poses'/name/seed/version/'polish.json').exists():continue
                tasks.append((name,seed,version,mode=='repeat'))
    print('pending',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(single,tasks):print(*row,flush=True)
