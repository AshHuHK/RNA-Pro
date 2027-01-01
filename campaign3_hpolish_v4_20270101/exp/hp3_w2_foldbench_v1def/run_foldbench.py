"""Use the frozen host and the unmodified Protenix sampler, confidence head and CIF writer."""
import ast,hashlib,json,os,sys,importlib,shutil
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
D=Path(__file__).resolve().parent
TEAM=D.parents[1]; SRC=D/'src'
INPUT=D/'foldbench_inputs.json'
INPUT_SHA='5fe2525059e93836b010f9f6f0099ecc6df68c97ff3252740002ec19d4fe0102'
FIRST=20270201
FLAVOR,RUNID=sys.argv[1:]
assert RUNID.isalnum() and RUNID.startswith('gpu') and FLAVOR in ('v1def','v2')
SINGLE=FLAVOR=='v1def'
DIM=128 if SINGLE else 256
JOB=D/RUNID
SENT=D/'sentinel_fb01'/FLAVOR
RESULTS=D/'results'
def audit(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p.suffix.lower() in ('.pdb','.cif','.mmcif','.ent','.parquet') and p.name!='components.cif':
        if not (p.is_relative_to(SENT) or p.is_relative_to(RESULTS)):raise PermissionError(p)
    if not p.is_relative_to(TEAM):return
    if p in (INPUT,D/'run_foldbench.py',D/'engine.sha256',D/'writer.sha256',D/'PLAN.md'):return
    if any(p.is_relative_to(t) for t in (JOB,SRC,SENT,RESULTS,D/'runtime')):return
    raise PermissionError(p)
sys.addaudithook(audit)
sys.path.insert(0,str(SRC))
module='host_v1' if SINGLE else 'host_v2'
H=importlib.import_module(module)
sys.modules['trajectory_host']=H
from trajectory_host import *
from loop_c import replay
from confidence import native_confidence,sc
from protenix.data.core import ccd
from runner.inference import fix_cterminal_carboxyl_oxygens
from runner.dumper import DataDumper
assert Path(H.__file__).resolve()==SRC/(module+'.py')
for k in ('runner.inference','runner.dumper','protenix.data.utils'):
    assert Path(sys.modules[k].__file__).resolve().is_relative_to(PRO.resolve())
for k in ('loop_c','confidence'):assert Path(sys.modules[k].__file__).resolve()==SRC/(k+'.py')
f=SRC/'run_lig.py'
assert file_sha(f)=='01001de74ad9cf92734b8ee02acf1b7097e09ec1bfadd26dd66a13f4ef5aa818'
wanted='write seal guard check_stop digest features cap save_tape trace_hash NullForce zero_gate checks'.split()
units=[n for n in ast.parse(f.read_bytes()).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in wanted]
assert [n.name for n in units]==wanted
exec(compile(ast.Module(body=units,type_ignores=[]),str(f),'exec'))
def integrity():
    check_stop()
    for manifest in ['engine.sha256','writer.sha256']:
        for line in (D/manifest).read_text().splitlines():
            h,p=line.split('  ',1)
            assert file_sha(D/p)==h
    assert file_sha(INPUT)==INPUT_SHA
    assert guard(SRC)=='201c3f08dbd2b00394632f0b3ac8c7780d726ea0ddef1720b25a567fb0004fd6'

def capture_input(net,desc,seed,dest):
    entities=[]
    process=InferenceDataset.process_one
    def collect(*args,**kwargs):
        data,atom_array,tm=process(*args,**kwargs)
        entities.append({k:v for k,v in data['entity_poly_type'].items() if v!='non-polymer'})
        return data,atom_array,tm
    ip=dest/'input.json'
    write(ip,[desc])
    with patch.object(InferenceDataset,'process_one',collect):
        kw,atoms,meta,z=cap(net,desc,seed,ip)
    assert len(entities)==1
    feat=kw['input_feature_dict']
    arr={k:np.asarray(getattr(atoms,k),dtype='U') for k in ('atom_name','res_name','chain_id','element')}
    arr.update(res_id=np.asarray(atoms.res_id,dtype=np.int64),
               token=feat['atom_to_token_idx'].cpu().numpy().astype('int64'))
    n_rna=int(np.isin(arr['res_name'],list('ACGU')).sum())
    assert n_rna>0 and not (set(arr['element'])&{'H','D'})
    assert torch.isfinite(feat['ref_pos']).all()
    info=features(feat)
    write(dest/'features.json',info)
    meta.update(name=desc['name'],seed=seed,model=NAME,n_rna=n_rna,n_protein=len(atoms)-n_rna,
        input_sha=file_sha(ip),features_sha=file_sha(dest/'features.json'),input_list_sha=INPUT_SHA,
        atoms_sha={k:digest(v) for k,v in arr.items()},weights=WEIGHT_SHA,
        n_tokens=int(arr['token'].max()+1),entity_poly_type=entities[0])
    return kw,atoms,meta,z,arr,info

def native_draw(net,kw,seed,tape):
    trace=[]
    def record(mod,args,kwargs):trace.append(kwargs['x_noisy'].clone())
    seed_all(seed)
    hook=net.diffusion_module.register_forward_pre_hook(record,with_kwargs=True)
    # Observe, but never supply or alter, the native random variates.
    normal=torch.randn
    from protenix.model import utils as sampler_utils
    native_rotation=sampler_utils.uniform_random_rotation
    rotations=[]
    def observe_rot(*args,**kwargs):
        result=native_rotation(*args,**kwargs)
        rotations.append(result.clone())
        return result
    seen=[]
    def observe(*args,**kwargs):
        sample=normal(*args,**kwargs)
        seen.append(sample.clone())
        return sample
    try:
        with patch.object(torch,'randn',observe),patch.object(sampler_utils,'uniform_random_rotation',observe_rot):
            xyz=net.sample_diffusion(**kw)
    finally:hook.remove()
    assert len(trace)==200 and xyz.dtype==torch.float32 and torch.isfinite(xyz).all()
    assert len(rotations)==200 and identical(torch.stack(rotations),tape['rotation'].cpu())
    assert identical(kw['noise_schedule'],tape['schedule'])
    assert len(seen)==401 and identical(seen[0],tape['eps0'])
    assert identical(torch.stack(seen[1::2]),tape['translation'])
    assert identical(torch.stack(seen[2::2]),tape['eps'])
    return xyz,trace_hash(trace)

def official_output(net,kw,z,atoms,xyz,meta,arr,dest):
    bundle=[]
    full=sc.compute_full_data_and_summary
    def keep(*args,**kwargs):
        out=full(*args,**kwargs)
        bundle.append(out)
        return out
    with patch.object(sc,'compute_full_data_and_summary',keep):
        conf=native_confidence(net,kw,z,xyz)
    assert len(bundle)==1
    write(dest/'raw_conf.json',conf)
    summaries,data=bundle[0]
    corrected=fix_cterminal_carboxyl_oxygens(xyz,atoms)
    assert corrected.dtype==torch.float32 and torch.isfinite(corrected).all()
    delta=(corrected-xyz).abs().amax(-1)[0]
    moved=torch.where(delta>0)[0].tolist()
    assert all(str(arr['atom_name'][i]) in ('O','OXT') for i in moved)
    meta.update(cterm_atom_indices=moved,cterm_max_abs=float(delta.max()),ranking_score=conf['ranking_score'])
    np.save(dest/'pre_cterm.npy',xyz.cpu().numpy(),allow_pickle=False)
    np.savez(dest/'raw.npz',xyz=corrected.cpu().numpy(),**arr)
    dump=DataDumper(str(dest),need_atom_confidence=True,sorted_by_ranking_score=True)
    dump.dump_predictions(pred_dict=dict(coordinate=corrected,summary_confidence=summaries,full_data=data),
                 dump_dir=str(dest),pdb_id=meta['name'],atom_array=atoms,entity_poly_type=meta['entity_poly_type'],seed=meta['seed'])
    folder=dest/'predictions'
    stem=meta['name']
    for kind,ext in [('', 'cif'),('_summary_confidence','json'),('_full_data','json')]:
        assert (folder/(stem+kind+'_sample_0.'+ext)).stat().st_size
    seal(folder)
    original=folder/(stem+'_sample_0.cif')
    shutil.copyfile(original,dest/'raw.cif')
    assert file_sha(original)==file_sha(dest/'raw.cif')
    meta.update(cif_sha=file_sha(original),official_sha=guard(folder),raw_sha=file_sha(dest/'raw.npz'),
                conf_sha=file_sha(dest/'raw_conf.json'),trace_sha=file_sha(dest/'steps.json'))

@torch.no_grad()
def main():
    integrity()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and D.name=='hp3_w2_foldbench_v1def' and not (D/'SHA256SUMS').exists()
    JOB.mkdir()
    rows=json.loads(INPUT.read_bytes())
    assert [r['name'] for r in rows]==[f'fb{i:02d}' for i in range(1,10)]
    for r in rows:
        assert set(r)=={'name','sequences'}
        for item in r['sequences']:
            assert len(item)==1 and set(item)<={'proteinChain','rnaSequence'}
            q=next(iter(item.values()))
            assert set(q)=={'count','sequence'} and q['count']==1
    ccddict=dict(checks())
    net,state,info=load_host(JOB,1)
    assert info['params']==(368484735 if SINGLE else 464442431) and info['verified_before']==4174
    assert info['c_z']==(128 if SINGLE else 256) and info['steps']==200 and info['cycles']==10
    write(JOB/'host.json',dict(**info,ccd=ccddict,input_list_sha=INPUT_SHA,src_sha=guard(SRC)))
    tasks=[(rows[0],FIRST,True)]
    if SINGLE:tasks.extend((r,s,False) for r in rows for s in range(FIRST,FIRST+3))
    inventory=[]
    for desc,seed,sentinel in tasks:
        name=desc['name']
        integrity()
        dest=SENT if sentinel else RESULTS/name/str(seed)
        dest.mkdir(parents=True)
        print('BEGIN',name,seed,sentinel,flush=True)
        kw,atoms,meta,z,arr,ft=capture_input(net,desc,seed,dest)
        tape=tape_for(kw,seed)
        h=save_tape(dest/'tape.npz',tape)
        meta.update(tape_sha=h,sentinel=sentinel,engine_sha=file_sha(D/'engine.sha256'))
        if sentinel:
            compare,hs=zero_gate(net,state,info,kw,meta.copy(),JOB/'gate0',tape,False)
            assert file_sha(JOB/'gate0/tape.npz')==h
        start=tick()
        xyz,trace=native_draw(net,kw,seed,tape)
        meta.update(elapsed_s=tick()-start,native_randn_verified=401,native_rotations_verified=200)
        if sentinel:
            assert identical(compare,xyz) and hs==trace
            del compare
        write(dest/'steps.json',trace)
        official_output(net,kw,z,atoms,xyz,meta,arr,dest)
        assert features(kw['input_feature_dict'])==ft and save_tape(dest/'tape.npz',tape)==h
        assert verify(net,state)==4174
        if name=='fb01' and seed==FIRST and not sentinel:
            old=json.loads((SENT/'meta.json').read_bytes())
            for k in ['input_sha','tape_sha','atoms_sha','features_sha','raw_sha','conf_sha','cif_sha','trace_sha']:
                assert meta[k]==old[k],k
        write(dest/'meta.json',meta)
        seal(dest)
        inventory.append(dict(name=name,seed=seed,sentinel=sentinel,path=str(dest.relative_to(D)),
            sha=guard(dest),tape_sha=h,cif_sha=meta['cif_sha'],rank_score=meta['ranking_score']))
        print('DONE',name,seed,sentinel,meta['atoms'],round(meta['elapsed_s'],2),meta['cif_sha'][:10],flush=True)
        del z,kw,atoms,tape,xyz
    integrity()
    write(JOB/'verified.json',dict(inventory=inventory,verified_after=verify(net,state)))
    seal(JOB)
    print('COMPLETE',FLAVOR,len(inventory),flush=True)
if __name__=='__main__':main()
