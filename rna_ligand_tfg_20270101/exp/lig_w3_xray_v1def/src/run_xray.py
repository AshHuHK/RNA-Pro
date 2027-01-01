"""Wave 3 raw inference. Input whitelist only. Fixed seed pairing."""
import csv, hashlib, json, os, sys, importlib, shutil
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
SRC=Path(__file__).resolve().parent
W=SRC.parent
TEAM=W.parents[1]
FLAVOR,RUNID=sys.argv[1:]
assert FLAVOR in ('v1def','v2') and RUNID.isalnum() and RUNID.startswith(FLAVOR)
SINGLE=FLAVOR=='v1def'
JOB=W/RUNID
assert FLAVOR=='v1def'
RESULTS=W/'results'
INPUT=W/'xray_confirm_inputs.tsv'
INPUT_SHA='1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec'
FIRST=20270121
SRC_NAME='host_v1' if SINGLE else 'host_v2'
DIM=128 if SINGLE else 256
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.pdb','.cif','.mmcif','.parquet','.ent') and p.name!='components.cif':raise PermissionError(p)
    if not p.is_relative_to(TEAM):return
    if p ==INPUT or any(p.is_relative_to(q) for q in (SRC,JOB,RESULTS,W/'runtime')):return
    raise PermissionError(p)
sys.addaudithook(audit)
H=importlib.import_module(SRC_NAME)
sys.modules['trajectory_host']=H
from trajectory_host import *
from loop_c import replay
from confidence import native_confidence
from protenix.data.core import ccd
assert Path(H.__file__).resolve()==SRC/(SRC_NAME+'.py')
assert all(Path(sys.modules[m].__file__).resolve()==SRC/(m+'.py') for m in ('confidence','loop_c'))

def write(p,x):
    with p.open('x') as f:json.dump(x,f,allow_nan=False,ensure_ascii=False,sort_keys=True)
def seal(folder):
    with (folder/'SHA256SUMS').open('x') as f:
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS':print(file_sha(p),p.name,sep='  ',file=f)
def guard(d):
    lines=(d/'SHA256SUMS').read_text().splitlines()
    assert len(lines)==len({p.name for p in d.iterdir() if p.is_file()})-1>0
    assert set(lines)=={file_sha(p)+'  '+p.name for p in d.iterdir() if p.is_file() and p.name!='SHA256SUMS'}
    return file_sha(d/'SHA256SUMS')
def check_stop():
    if any((TEAM/f).exists() for f in ('STOP','PAUSE')):raise SystemExit(3)
def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()
def features(feat):
    return {k:dict(shape=list(x.shape),dtype=str(x.dtype),sha256=digest(x.detach().cpu().contiguous().numpy()))
            for k,x in feat.items() if torch.is_tensor(x)}
def cap(net,desc,seed,ip):
    zs=[]
    orig=net.get_pairformer_output
    def keep(*args,**kwargs):
        result=orig(*args,**kwargs)
        zs.append(result[2].clone())
        return result
    net.configs.input_json_path=str(ip)
    with patch.object(net,'get_pairformer_output',keep):
        kw,atoms,meta=capture(net,desc,seed)
    assert len(zs)==1 and zs[0].shape[-1]==DIM and zs[0].dtype==torch.float32
    return kw,atoms,meta,zs[0]
def polymers(row):
    return row['seq'].split(','),(row['protein'].split(',') if row['protein'] else [])
def descriptor(row):
    import itertools
    rr,pp=polymers(row);entries=[]
    for kind,seqs in [('rnaSequence',rr),('proteinChain',pp)]:
        for seq,copies in itertools.groupby(seqs):
            entries.append({kind:dict(sequence=seq,count=len(list(copies)))})
    entries.append(dict(ligand=dict(ligand='CCD_'+row['ccd'],count=int(row['n_lig']))))
    return dict(name='xray',sequences=entries)
def layout(kw,atoms,row):
    feat=kw['input_feature_dict']
    arr={k:np.asarray(getattr(atoms,k),dtype='U') for k in ('atom_name','res_name','chain_id','element')}
    arr.update(res_id=np.asarray(atoms.res_id,dtype=np.int64),token=feat['atom_to_token_idx'].cpu().numpy().astype('int64'))
    rr,pp=polymers(row);lig=row['ccd'];ncopy=int(row['n_lig'])
    spec=[('rna',v) for v in rr]+[('protein',v) for v in pp]+[('ligand',lig)]*ncopy
    from rdkit import Chem
    from Bio.SeqUtils import seq1
    q=ccd.get_component_rdkit_mol(lig)
    assert q and q.ref_conf_id>=0 and q.ref_conf_type=='rdkit'
    mol=Chem.Mol(q);Chem.SanitizeMol(mol)
    groups=list(dict.fromkeys(arr['chain_id'].tolist()))
    assert len(groups)==len(spec) and torch.isfinite(feat['ref_pos']).all()
    assert not set(arr['element'])&{'H','D'}
    pos=tok=0;layout=[];total={'rna':0,'protein':0,'ligand':0}
    for ch,(kind,s) in zip(groups,spec,strict=True):
        ix=np.flatnonzero(arr['chain_id']==ch);end=pos+len(ix);new=tok+(q.GetNumHeavyAtoms() if kind=='ligand' else len(s))
        assert np.array_equal(ix,np.arange(pos,end)) and np.array_equal(np.unique(arr['token'][ix]),np.arange(tok,new))
        if kind=='ligand':
            assert len(ix)==len(set(arr['atom_name'][ix]))==q.GetNumHeavyAtoms()
            assert set(arr['res_name'][ix])=={lig} and torch.all(feat['ref_mask'][pos:end]>0)
        else:
            for j in ix:
                c=arr['res_name'][j]
                assert s[arr['token'][j]-tok]==(c if kind=='rna' else seq1(str(c)))
        layout.append(dict(kind=kind,chain=str(ch),atoms=[pos,end],tokens=[tok,new]))
        total[kind]+=int(len(ix));pos=end;tok=new
    assert pos==len(atoms)
    return arr,dict(n_rna=total['rna'],n_lig=total['ligand'],n_protein=total['protein'],n_mg=0,copies=ncopy,chain_layout=layout,
             ref_conf_id=q.ref_conf_id,ref_conf_type=q.ref_conf_type,canonical_smiles=Chem.MolToSmiles(mol,True),atoms_sha={k:digest(v) for k,v in arr.items()})
def save_tape(p,tape):
    if not p.exists():np.savez(p,**{k:v.cpu().numpy() for k,v in tape.items()})
    with np.load(p,allow_pickle=False) as z:
        assert set(z)==set(tape) and all(identical(torch.from_numpy(z[k]).cuda(),tape[k]) for k in z)
    return file_sha(p)
def trace_hash(xs):
    return [digest(x.cpu().contiguous().numpy()) for x in xs]
class NullForce:
    def __init__(self):self.calls=0
    def __call__(self,y,t):
        self.calls+=1
        return torch.zeros_like(y)
@torch.no_grad()
def zero_gate(net,state,info,kw,meta,root,tape,paired_noise):
    seed=FIRST
    root.mkdir()
    # First compare an untouched native draw. Then feed the common RNA-prefix
    # noise at the native sampler's random-input boundary and repeat both VJPs.
    values=dict(meta,**{k:v for k,v in info.items() if k!='model'})
    values.update(tape_sha=save_tape(root/'tape.npz',tape),paired_noise=paired_noise)
    orig=[]
    def record(mod,args,kwargs):orig.append(kwargs['x_noisy'].clone())
    calls=[]
    def normal(*args,**kwargs):
        assert not args and 'size' in kwargs
        ix=len(calls)
        if ix==0: v=tape['eps0']
        elif ix%2: v=tape['translation'][(ix-1)//2]
        else: v=tape['eps'][(ix-2)//2]
        assert tuple(kwargs['size'])==tuple(v.shape) and v.dtype==kwargs.get('dtype',torch.float32)
        assert v.device.type=='cuda' and torch.device(kwargs['device']).type=='cuda'
        calls.append(ix)
        return v.clone()
    seed_all(seed)
    hook=net.diffusion_module.register_forward_pre_hook(record,with_kwargs=True)
    try:
        with (patch.object(torch,'randn',normal) if paired_noise else nullcontext()):
            native=net.sample_diffusion(**kw)
    finally:hook.remove()
    assert len(orig)==200 and len(calls)==(401 if paired_noise else 0)
    values['randn_replay_calls']=len(calls)
    np.save(root/'native.npy',native.cpu().numpy(),allow_pickle=False)
    def hash_trace(xs):
        return [hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest() for x in xs]
    values['native_input_sha256']=hash_trace(orig)
    for mode in ('full','window'):
        check_stop()
        trace=[]
        full=mode=='full'
        force=None if full else NullForce()
        pred,log=replay(kw,tape,zero_vjp=full,force=force,trace=trace)
        log.update(max_diff=float((pred-native).abs().max()),exact_steps=sum(identical(x,y) for x,y in zip(orig,trace)))
        assert len(trace)==log['exact_steps']==200 and log['max_diff']==0. and identical(native,pred)
        assert log['vjps']==(200 if full else 66) and (full or force.calls==66)
        assert log['max_force_grad_dx']==[0.,0.,0.]
        assert [s['i'] for s in log['steps']]==list(range(200) if full else range(94,160))
        np.save(root/(mode+'.npy'),pred.cpu().numpy(),allow_pickle=False)
        assert file_sha(root/'native.npy')==file_sha(root/(mode+'.npy'))
        log['input_sha256']=hash_trace(trace)
        assert log['input_sha256']==values['native_input_sha256']
        values[mode]=log
        print('Gate',root.name,mode,{k:v for k,v in log.items() if k not in ('steps','input_sha256')},flush=True)
    values['verified_after']=verify(net,state)
    assert values['verified_after']==info['verified_before']
    write(root/'gate.json',values)
    seal(root)
    return native,values["native_input_sha256"]


def checks():
    for name,h in [('components.cif','bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5'),
                ('components.cif.rdkit_mol.pkl','d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35')]:
        p=Path(os.environ['PROTENIX_ROOT_DIR'])/'common'/name
        assert file_sha(p)==h
        yield name,h

@torch.no_grad()
def main():
    check_stop()
    src=guard(SRC)
    assert file_sha(INPUT)==INPUT_SHA
    with INPUT.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==len({r['id'] for r in rows})==5
    JOB.mkdir()
    ccddict=dict(checks())
    net,state,info=load_host(JOB,1)
    assert info['params']==(368484735 if SINGLE else 464442431) and info['verified_before']==4174
    assert info['c_z']==DIM and info['steps']==200 and info['cycles']==10
    write(JOB/'host.json',dict(**info,ccd=ccddict,input_sha=INPUT_SHA,src_sha=src))
    inventory=[]
    for ix,r in enumerate(rows):
        name,seq,lig=r['id'],r['seq'].replace(',',''),r['ccd']
        for seed in range(FIRST,FIRST+3):
            sentinel=ix==0 and seed==FIRST
            group=RESULTS/name/str(seed)
            group.mkdir(parents=True)
            for arm,nmg in [('L0',0)]:
                check_stop()
                dest=group/arm
                dest.mkdir()
                desc=descriptor(r)
                ip=dest/'input.json'
                write(ip,[desc])
                kw,atoms,meta,z=cap(net,desc,seed,ip)
                arr,extra=layout(kw,atoms,r)
                feat=kw['input_feature_dict']
                ft=features(feat)
                write(dest/'features.json',ft)
                tape=tape_for(kw,seed)
                h=save_tape(dest/'tape.npz',tape)
                if not nmg:base_sha=h
                meta.update(extra,name=name,seed=seed,arm=arm,nucleotide_count=len(seq),model=NAME,
                    input_sha=file_sha(ip),features_sha=file_sha(dest/'features.json'),
                    ccd=lig,roster_sha=INPUT_SHA,ccd_sha=ccddict,src_sha=src,weights=WEIGHT_SHA,
                    shared_prefix_tape_sha=base_sha,seq_sha=hashlib.sha256(seq.encode()).hexdigest())
                print('START',name,seed,arm,meta['atoms'],meta['n_lig'],flush=True)
                if sentinel:
                    ref,expected=zero_gate(net,state,info,kw,meta,JOB/(arm+'_paired'),tape,bool(nmg))
                trace=[]
                start=tick()
                raw_xyz,log=replay(kw,tape,trace=trace)
                elapsed=tick()-start
                assert log['updates']==len(trace)==200 and log['vjps']==0 and log['steps']==[]
                assert raw_xyz.shape==(1,len(atoms),3) and torch.isfinite(raw_xyz).all()
                assert raw_xyz.dtype==torch.float32
                hashes=trace_hash(trace)
                if sentinel:assert identical(raw_xyz,ref) and hashes==expected
                write(dest/'steps.json',hashes)
                np.savez(dest/'raw.npz',xyz=raw_xyz.cpu().numpy(),**arr)
                write(dest/'raw_conf.json',native_confidence(net,kw,z,raw_xyz))
                assert features(feat)==ft
                meta.update(log,tape_sha=h,elapsed_s=elapsed,atom_order_sha=hashlib.sha256(json.dumps(
                            meta['atoms_sha'],sort_keys=True).encode()).hexdigest(),
                            raw_sha=file_sha(dest/'raw.npz'),conf_sha=file_sha(dest/'raw_conf.json'),
                            trace_sha=file_sha(dest/'steps.json'))
                write(dest/'meta.json',meta)
                seal(dest)
                inv=dict(name=name,seed=seed,arm=arm,path=str(dest.relative_to(W)),sha=guard(dest),
                         raw_sha=meta['raw_sha'],conf_sha=meta['conf_sha'],features_sha=meta['features_sha'],
                         tape_sha=h,trace_sha=meta['trace_sha'])
                inventory.append(inv)
                print('DONE',name,seed,arm,round(elapsed,3),h[:12],flush=True)
                del kw,feat,z,trace,atoms
            assert verify(net,state)==4174 and guard(SRC)==src
    assert len(inventory)==15
    write(JOB/'verified.json',dict(inventory=inventory,verified_after=verify(net,state),src_sha=src))
    seal(JOB)
    print('COMPLETE',RUNID,len(inventory),flush=True)
if __name__=='__main__':main()
