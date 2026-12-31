"""Evaluate one single-chain prediction. No model, reference or label access.

evaluate() is strict about the two K ions. RNA-only controls use evaluate_rna().
Reduce/Probe is RNA-only. Ion checks use the unrounded FP32 prediction.
"""
from pathlib import Path
import itertools
import numpy as np

F = np.float32


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


# RNA-only utility adapted from the fixed allatom.py, with subprocess cwd here.
import os,subprocess,re
D=Path(__file__).resolve().parent
TOOLS=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/v2_overnight/mc3d_phase0_data/validation_tools')
def pdb_string(x,seq):
    lines=[]
    for n,((i,a),(px,py,pz)) in enumerate(sorted(x.items()),1):
        name=((' '+a).ljust(4) if len(a)<4 else a)
        lines.append(f'ATOM  {n:5d} {name:4s} {seq[i]:>3s} A{i+1:4d}    {px:8.3f}{py:8.3f}{pz:8.3f}  1.00  0.00          {a[0]:>2s}')
    return '\n'.join(lines)+'\nTER\nEND\n'
def assess_probe(x,seq):
    env=dict(os.environ,REDUCE_HET_DICT=str(TOOLS/'reduce_wwPDB_het_dict.txt'))
    def invoke(name,flags,inp):
        q=subprocess.run([str(TOOLS/name),*flags,'-'],input=inp,text=True,capture_output=True,cwd=D,env=env,timeout=150)
        if q.returncode:raise ValueError(q.stderr[-320:])
        return q.stdout
    hyd=invoke('reduce',['-quiet','-oh','-his','-flip','-keep','-allalt','-limit120','-pen9999'],pdb_string(x,seq))
    n=sum(r.startswith(('ATOM  ','HETATM')) for r in hyd.splitlines())
    assert n>len(x)
    flags=['-q','-mc','-het']
    check=invoke('probe',flags+['-dumpatominfo','ogt10 not water'],hyd)
    assert n==int(re.search(r'atoms selected:\s*(\d+)',check)[1])
    text=invoke('probe',['-u',*flags,'-once','-NOVDWOUT','-CON','ogt10 not water','ogt10'],hyd)
    hbond=set();bad={}
    for line in text.splitlines():
        if not line.strip():continue
        f=line.split(':')
        assert len(f)>=8
        pair=tuple(sorted(f[3:5]))
        if f[2]=='hb':hbond.add(pair)
        elif f[2]=='bo' and float(f[7])<=-.4:
            bad[pair]=max(-float(f[7]),bad.get(pair,0.))
    pairs=bad.keys()-hbond
    return dict(probe_atoms=n,added_H=n-len(x),probe_clashes=len(pairs),clashscore=1000*len(pairs)/n,
                probe_worst=max([bad[p] for p in pairs]+[0.]))

def monomer(base,has_op3):
    # Independent canonical heavy-atom connectivity of standard ribonucleotides.
    chains=["OP1 P OP2","P O5' C5' C4' O4' C1' C2' C3' C4'","C2' O2'","C3' O3'"]
    if has_op3:
        chains.append('P OP3')
    if base in 'AG':
        chains+=["C1' N9 C8 N7 C5 C6 N1 C2 N3 C4 C5","C4 N9"]
        chains+=['C6 N6'] if base=='A' else ['C6 O6','C2 N2']
    else:
        chains+=["C1' N1 C2 N3 C4 C5 C6 N1","C2 O2","C4 N4" if base=='C' else "C4 O4"]
    for chain in chains:
        v=chain.split()
        yield from zip(v,v[1:])


def norm(d):
    return np.sqrt((d*d).sum(axis=-1,dtype=F))


def _load(folder,label,seq,k2):
    check(label in ('raw','polished') and seq and set(seq)<=set('AGCU'),'endpoint or sequence')
    with np.load(folder/(label+'.npz'),allow_pickle=False) as f:
        xyz,tok,names=f['xyz'],f['token'],f['atom_name']
        check(tok.ndim==1 and tok.dtype.kind in 'iu' and
              names.shape==tok.shape==f['res_name'].shape==f['chain_id'].shape and
              set(tok.tolist())==set(range(len(seq))) and len(set(f['chain_id']))==1 and
              all(seq[i]==b for i,b in zip(tok,f['res_name'])), 'RNA token or chain mismatch')
        check(xyz.shape==(1,len(tok),3) and xyz.dtype==F and np.isfinite(xyz).all(),'RNA xyz')
    if k2:
        with np.load(folder/(label+'_ions.npz'),allow_pickle=False) as f:
            ions=f['xyz']
            check([str(e).upper() for e in f['element']]==['K','K'] and ions.shape==(1,2,3)
                  and ions.dtype==F and np.isfinite(ions).all(),'K2 xyz or elements')
            ions=ions[0]
    else:
        check(not (folder/(label+'_ions.npz')).exists(),'unexpected ion payload for RNA-only control')
        ions=np.empty((0,3),dtype=F)
    keys=[(int(i),str(a)) for i,a in zip(tok,names)]
    check(len(set(keys))==len(keys),'duplicate atom')
    return dict(zip(keys,xyz[0])),ions


def safety(x,ions,seq):
    """Fail closed on incomplete heavy atom graphs. Include all RNA neighbours
    except covalent O3'-P, count each ion-RNA and ion-ion contact once.
    """
    at={k:j for j,k in enumerate(x)}
    tok=np.array([i for i,a in x],dtype=np.int64)
    xyz=np.stack(list(x.values()))
    check(xyz.shape==(len(x),3) and ions.shape in ((0,3),(2,3)) and xyz.dtype==ions.dtype==F
          and np.isfinite(xyz).all() and np.isfinite(ions).all(),'FP32 coordinates required')
    bonds=[]; chiral=[]
    for i,b in enumerate(seq):
        for a,c in monomer(b,(i,'OP3') in at):
            check((i,a) in at and (i,c) in at,f'incomplete residue {i} {a}-{c}')
            bonds.append((at[i,a],at[i,c]))
        chiral.append([at[i,k] for k in ("C1'","O4'","C2'",'N9' if b in 'AG' else 'N1')])
    check(len(at)==len(set(itertools.chain.from_iterable(bonds))), 'unexpected RNA atom')
    i,j=np.asarray(bonds).T
    d=norm(xyz[i]-xyz[j])
    q=xyz[chiral]
    v=q[:,1:]-q[:,:1]
    sign=(np.cross(v[:,0],v[:,1])*v[:,2]).sum(axis=-1,dtype=F)
    i,j=np.array([(at[k,"O3'"],at[k+1,'P']) for k in range(len(seq)-1)],dtype=np.int64).reshape(-1,2).T
    links=norm(xyz[i]-xyz[j])
    valid=np.triu(tok[:,None]!=tok[None,:],1)
    valid[i,j]=valid[j,i]=False
    i,j=np.nonzero(valid)
    nonbond=norm(xyz[i]-xyz[j])
    ion=(np.concatenate((norm(xyz-ions[0]),norm(xyz-ions[1]),norm(ions[:1]-ions[1])))
         if len(ions) else np.empty(0,dtype=F))
    out=dict(clash_lt15=int((nonbond<1.5).sum()),clash_lt20=int((nonbond<2.).sum()),
             ccd_bond_outliers=int(((d<1.)|(d>2.)).sum()),c1_chirality_nonpos=int((sign<=0).sum()),
             o3p_missing=len(seq)-1-len(links),o3p_lt13=int((links<1.3).sum()),o3p_gt2=int((links>2.).sum()))
    out['safety_ok']=not any(out.values())
    for key,threshold in [('clash_lt15',1.5),('clash_lt20',2.)]:
        out['ion_'+key]=int((ion<threshold).sum())
        out['all_'+key]=out['ion_'+key]+out[key]
    out.update(all_safety_ok=out['safety_ok'] and not out['ion_clash_lt20'],ccd_bonds=len(d),
               ccd_min=float(d.min()),ccd_max=float(d.max()),
               o3p_out_152_170=int(((links<1.52)|(links>1.70)).sum()))
    return out


def _evaluate(folder,label,seq,k2):
    x,ions=_load(Path(folder),label,seq,k2)
    with np.errstate(over='raise',invalid='raise'):
        gates=safety(x,ions,seq)
    probe=assess_probe(x,seq)
    return x,ions,gates,probe


def evaluate(folder,label,seq):
    """Return keyed FP32 RNA, [2,3] FP32 K+, seven-gate counts, RNA Probe data."""
    return _evaluate(folder,label,seq,True)


def evaluate_rna(folder,label,seq):
    """Explicit RNA-only control, ions have shape [0,3]."""
    return _evaluate(folder,label,seq,False)
