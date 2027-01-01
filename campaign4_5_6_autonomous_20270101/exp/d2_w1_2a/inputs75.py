"""Read-only §75 data interface. No pose generation, scoring, output or model imports."""
from pathlib import Path
from functools import lru_cache
from types import ModuleType
import ast, csv, hashlib, json, os, pickle, sys
import torch
import numpy as np
from rdkit import Chem

D = Path(__file__).resolve().parent
T = D.parents[1]
A = D.parent/'d2_a72_audit'
B = T/'audits/d2_b73_review'
O = D.parent/'if4_w1_p0'
I = D.parent/'if4_a65/io_w0.py'
F = np.float32
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.dont_write_bytecode
W0 = sorted('7E9I 7EOI 7TD7 8Q6N 8U5J 9BZC 8D28 8KHH'.split())
WRONG = set('7E9I 7EOI 8U5J 8D28 8KHH'.split())
PIN = {
    A/'base.py':'7767e0a67ba29a9cb0d99d3df6288907838baf7c054797f0375a9cf5f7f286c5',
    A/'assembly.py':'9a19d56bd9b606e3f6ff5f5169271388d012a46ee243aa1ff0b77b09800152a2',
    A/'train.tsv':'867fa90c0e6baa619c02b504f436cb5b79cc6ade77b50de67de24f9b4e2b4500',
    A/'internal_dev.tsv':'94ed23d4af9a23c1a1dc43c60012d7eb7fc9c722afb1c4d39e7d228fbb765171',
    A/'chem/ccd.json':'d5404aae2255423f06e9997bdbd3ff1a24457aa841d344938cbb2323d7dd49a3',
    A/'chem/type_ccd.py':'828b2b66517fc352ed8d5fc26ea45123a92a34993d1c4d08cf1c591ec709d3af',
    B/'partition_capacity.tsv':'5f524970aca9500a0fa9fca45edced183c2824b2d55f8ffc15b82345e3b83f7d',
    O/'inputs.sha256':'73de916f4cab6477b7baab0d12bf317b813b9a8ccd1b0cba66acdf1737fb1434',
    O/'inputs.log':'0b1dc1d0b026dcf5268ca5bdaf7979ea49a6bd3826f6db46437e08005fad2a86',
    I:'ba0ed3b1d0e2f58af7fee2b8615a37112882453f31401f4b69aa19a984df2c20'
}


def _check():
    assert not any((T/k).exists() for k in ('PAUSE','STOP'))


def _read(p):
    data = p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==PIN[p],p
    return data


def _rows(p):
    return list(csv.DictReader(_read(p).decode().splitlines(),delimiter='\t'))


@lru_cache(None)
def _catalog():
    rows = _rows(B/'partition_capacity.tsv')
    result = {}
    details = {}
    for split,filename,part,prefix,n,blocks,njoint,bjoint in (
        ('train','train.tsv','Train','t',27,5,6,3),
        ('dev','internal_dev.tsv','Dev','d',6,3,2,2)):
        def members(stage):
            r, = [r for r in rows if (r['stream'],r['partition'],r['stage'])==('pure',part,stage)]
            return set(json.loads(r['members']))
        clean,joint = members('clean'),members('post20_joint_clean')
        assert joint<=clean and len(clean)==n and len(joint)==njoint
        source = {r['id']:r for r in _rows(A/filename) if r['stream']=='RNA'}
        assert {k for k in source if k not in clean}==({'2QWY','2YGH','6CK5'} if split=='train' else set())
        assert len({source[k]['block'] for k in clean})==blocks
        assert len({source[k]['block'] for k in joint})==bjoint
        for j,k in enumerate(sorted(clean),1):
            name=f'{prefix}{j:02d}'
            r=source[k]
            assert r['assembly']==r['model']=='1' and r['n_c1']==r['n_nt']
            details[name]=r
            result[name]=dict(name=name,key=k,split=split,block=r['block'],joint=k in joint,wrong=False)
    for j,k in enumerate(W0,1):
        name=f'w{j:02d}'
        result[name]=dict(name=name,key=k,split='w0',block=k,joint=False,wrong=k in WRONG)
    assert len(result)==len({v['key'] for v in result.values()})==41
    return result,details


def index():
    _check()
    return [v.copy() for v in _catalog()[0].values()]


def _isolated(path):
    # Private globals, without modifying sys.path or shadowing caller modules.
    mod=ModuleType('_d2_75_'+path.stem)
    mod.__file__=str(path)
    exec(compile(_read(path),str(path),'exec'),vars(mod))
    return mod


def _functions(path,mod,names):
    keep=[f for f in ast.parse(_read(path)).body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert [f.name for f in keep]==names
    exec(compile(ast.Module(body=keep,type_ignores=[]),str(path),'exec'),vars(mod))


@lru_cache(None)
def _pre_io():
    mod=_isolated(A/'base.py')
    mod.F=F;mod.np=np;mod.Chem=Chem
    _functions(A/'assembly.py',mod,['expr','assembly','atoms','xyz'])
    _functions(A/'chem/type_ccd.py',mod,['clean'])
    return mod,json.loads(_read(A/'chem/ccd.json'))


@lru_cache(None)
def _graphs():
    io,meta=_pre_io()
    with (D.parent/'lig_a42_audit/ccd_sources.sha256').open() as f:
        next(f)
        h,p=next(f).strip().split('  ',1)
    assert h=='d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35'
    with open(p,'rb') as src:
        assert hashlib.file_digest(src,'sha256').hexdigest()==h
        src.seek(0)
        dictionary=pickle.load(src)
    result={}
    for code in sorted({r['ccd'] for r in _catalog()[1].values()}):
        g=meta[code]
        assert g['ok'] and g['organic'] and not g['additive']
        mol,atoms=io.clean(dictionary[code])
        assert atoms==list(zip(g['names'],g['elements'],strict=True))
        assert Chem.MolToSmiles(mol,True)==g['smiles']
        result[code]=mol
    return result


def _pack(chains,mol,u,v,perms=None):
    assert mol.GetNumConformers()==0 and mol.GetNumAtoms()==mol.GetNumHeavyAtoms()
    matches=mol.GetSubstructMatches(mol,uniquify=False,useChirality=True,maxMatches=10001)
    assert 0<len(matches)<=10000
    if perms is not None:assert list(map(list,matches))==perms
    assert v.dtype==u.dtype==F and v.shape==u.shape==(len(v),mol.GetNumAtoms(),3)
    assert len(v) in (1,2) and np.isfinite(v).all() and np.isfinite(u).all()
    return dict(chains=chains,mol=Chem.Mol(mol),anchor=torch.from_numpy(u.copy()),
                v=torch.from_numpy(v.copy()),perms=torch.tensor(matches,dtype=torch.long))


def _pre(r):
    a,meta=_pre_io()
    k=r['id'];ccd=r['ccd'];g=meta[ccd]
    assert a.dates[k]==r['date']<='2021-09-30' and a.sha(a.path(k))==r['sha256']
    b=a.get(k)
    assert a.stream(b)=='RNA'
    transforms={f'{c}@{op}':(c,R,t) for c,op,R,t in a.assembly(b)}
    rna,lig=[r[label].split(',') for label in ('rna_chains','ligand_chains')]
    raw=a.atoms(b,{transforms[t][0] for t in rna+lig})
    chains=[];copies=[];centers=[]
    for ident,seq in zip(rna,r['seq'].split(','),strict=True):
        c,R,t=transforms[ident];sel={}
        for atom in raw[c]:
            if atom[5]<=0:continue
            key=int(atom[0]),atom[2]
            assert 1<=key[0]<=len(seq) and seq[key[0]-1]==atom[1]
            if key not in sel or atom[5]>sel[key][5]:sel[key]=atom
        keys=sorted(sel)
        pos=a.xyz([sel[q] for q in keys],R,t)
        coords=dict(zip(keys,pos))
        centers.extend(coords[i,"C1'"] for i in range(1,len(seq)+1))
        for i in range(1,len(seq)):
            assert 1.3<=float(np.linalg.norm(coords[i,"O3'"]-coords[i+1,'P']))<=2.
        chains.append((seq,keys,torch.from_numpy(pos)))
    for ident in lig:
        c,R,t=transforms[ident]
        byname={row[2]:row for row in raw[c]}
        assert len(raw[c])==len(byname) and set(byname)==set(g['names'])
        rows=[byname[n] for n in g['names']]
        assert all(row[1]==ccd and not row[4] and row[5]==1 and row[3]==el.upper()
                   for row,el in zip(rows,g['elements'],strict=True))
        y=a.xyz(rows,R,t)
        assert (np.linalg.norm(np.asarray(centers)[:,None]-y,axis=2).min(1)<=10).sum()>=3
        copies.append(y)
    assert len(copies)==int(r['copies'])
    v=np.stack(copies)
    return _pack(chains,_graphs()[ccd],v,v)


@lru_cache(None)
def _w0_io():
    pins={Path(l[66:]):l[:64] for l in _read(O/'inputs.sha256').decode().splitlines()}
    ranks={}
    for line in _read(O/'inputs.log').decode().splitlines():
        k,base,seed,rank,h,_=line.split()
        if base=='v2':ranks[k,int(rank)]=(seed,h)
    assert set(ranks)=={(k,i) for k in W0 for i in (1,2,3)}
    m=_isolated(I)
    assert sorted(m.W)==W0 and all(pins[Path(p)]==h for p,h in m.seen.items())
    return m,pins,ranks


def _w0(k,domain,rank):
    m,pins,ranks=_w0_io()
    seed,h=ranks[k,rank]
    fp=m.V/k/seed/'L0/raw.npz'
    refpath=m.C/(k+'.cif')
    assert m.register(fp)==pins[fp]==h and m.register(refpath)==pins[refpath]
    ref,v=m.reference(k)
    pred,u,_=m.pred(fp,k,0)
    seq,key=m.Q[k]['seq'],m.Q[k]['ccd']
    ca=sorted(q for q in pred.keys()&ref.keys() if q[1]=="C1'")
    x,y=[m.pts([t[i] for i in ca]) for t in (pred,ref)]
    near=m.ds(y,v).min(1)<=10
    if domain=='ref':
        receptor=ref
        u=m.align(x[near],y[near])(u)
    else:
        receptor=pred
        v=m.align(y[near],x[near])(v)
    keys=sorted(receptor)
    rx=torch.from_numpy(m.pts([receptor[i] for i in keys]))
    return _pack([(seq,keys,rx)],m.graph(key),u[None],v[None],m.G[key]['perms'])


def load(name,domain='ref',rank=1):
    _check()
    catalog,details=_catalog()
    if name not in catalog or domain not in ('ref','pred') or type(rank)!=int or rank not in (1,2,3):
        raise ValueError('invalid case, receptor domain or native rank')
    if name in details:
        if domain!='ref' or rank!=1:raise ValueError('pre cases have one reference domain only')
        return _pre(details[name])
    return _w0(catalog[name]['key'],domain,rank)
