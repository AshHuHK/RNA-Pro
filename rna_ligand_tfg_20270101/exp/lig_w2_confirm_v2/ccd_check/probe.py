"""CPU-only v2 featurization and W0-compatible graph export. No model or pose used."""
import sys, hashlib, os, json, copy, random
from collections.abc import Mapping
from pathlib import Path
from eligibility import D, sha, allowed
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==D
pro=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
common=Path(os.environ['PROTENIX_ROOT_DIR'])/'common'
sys.path.insert(0,str(pro))
pinned={common/'components.cif':'bb31ae5cf6c8bc669924313077cb4231ee5ffefd3a20118cd14f3ec89f8bb6a5',
        common/'components.cif.rdkit_mol.pkl':'d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35',
        pro/'protenix/data/core/ccd.py':'c69019288f65cbf08ec42a9692ac8861ef506f7388d1ffb9cedc2a79ec6c3a95'}
for f,v in pinned.items():assert sha(f)==v,f
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if p==common/'components.cif':return
    if p.name.endswith(('.cif','.cif.gz','.mmcif','.pdb','.pt','.pth')):raise PermissionError(p)
    if p.is_relative_to(D.parents[2]) and not p.is_relative_to(D):raise PermissionError(p)
sys.addaudithook(guard)
import numpy as np
import torch
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
from rdkit import Chem,rdBase
from protenix.data.core import ccd
from protenix.data.inference.json_parser import build_ligand
from protenix.data.inference.infer_dataloader import InferenceDataset
from configs.configs_base import configs
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
assert ccd.RKDIT_MOL_PKL==common/'components.cif.rdkit_mol.pkl' and Path(ccd.COMPONENTS_FILE)==common/'components.cif'
def graph(k):
    q=ccd.get_component_rdkit_mol(k)
    print(k,q.ref_conf_id,q.ref_conf_type,q.GetNumHeavyAtoms())
    assert q and q.ref_conf_type=='rdkit' and q.ref_conf_id>=0
    m=Chem.Mol(q); idx={i:n for n,i in q.atom_map.items()};assert len(idx)==q.GetNumAtoms()
    for a in m.GetAtoms():a.SetProp('a_name',idx[a.GetIdx()])
    Chem.SanitizeMol(m);m=Chem.RemoveHs(m)
    assert m.GetNumHeavyAtoms()==m.GetNumAtoms() and len(Chem.GetMolFrags(m))==1
    names=[a.GetProp('a_name') for a in m.GetAtoms()]
    assert len(set(names))==len(names)
    Chem.AssignStereochemistry(m,cleanIt=True,force=True)
    m.RemoveAllConformers()
    perms=m.GetSubstructMatches(m,uniquify=False,useChirality=True,maxMatches=10001)
    assert 0<len(perms)<=10000 and m.GetNumConformers()==0
    smiles=Chem.MolToSmiles(m,True)
    print(k,len(names),len(perms),smiles,Chem.FindMolChiralCenters(m,includeUnassigned=True),[str(b.GetStereo()) for b in m.GetBonds() if b.GetStereo()])
    return dict(graph=m.ToBinary().hex(),names=names,elements=[a.GetSymbol() for a in m.GetAtoms()],smiles=smiles,perms=perms,ref_conf_id=q.ref_conf_id,rdkit=rdBase.rdkitVersion)
def save(name,x):
    with (D/name).open('x') as f:json.dump(x,f,allow_nan=False,sort_keys=True)
def cfg():
    def merge(dst,src):
        for k,v in src.items():
            if isinstance(v,Mapping) and isinstance(dst.get(k),Mapping):merge(dst[k],v)
            else:dst[k]=copy.deepcopy(v)
    base=copy.deepcopy({**configs,'data':data_configs,**inference_configs})
    merge(base,model_configs['protenix-v2'])
    cfg=parse_configs(base,arg_str='--model_name protenix-v2',fill_required_with_null=True)
    cfg.dump_dir,cfg.input_json_path=str(D/'tmp'),str(D/'cpu_inputs.json')
    cfg.use_template=cfg.use_rna_msa=cfg.use_msa=cfg.esm.enable=False
    cfg.model.N_cycle,cfg.sample_diffusion.N_step,cfg.sample_diffusion.N_sample=10,200,1
    cfg.dtype='fp32'
    cfg.enable_tf32=cfg.enable_efficient_fusion=cfg.infer_setting.dynamic_chunk_size=False
    cfg.enable_diffusion_shared_vars_cache=True
    cfg.infer_setting.chunk_size=cfg.infer_setting.sample_diffusion_chunk_size=None
    cfg.triangle_multiplicative=cfg.triangle_attention='torch'
    cfg.skip_amp.sample_diffusion=cfg.skip_amp.confidence_head=True
    assert cfg.model_name=='protenix-v2' and cfg.c_z==256 and not cfg.sample_diffusion.guidance.enable
    return cfg
def main():
    print('versions',sys.version,torch.__version__,rdBase.rdkitVersion)
    graphs={k:graph(k) for k in allowed.values()}
    ds=InferenceDataset(cfg())
    assert not ds.use_msa and not ds.use_rna_msa and not ds.use_template and not ds.esm_enable
    assert len(ds.inputs)==len(graphs)
    features={}
    for (pdb,k),desc in zip(allowed.items(),ds.inputs,strict=True):
        rna,lig=desc['sequences']
        seq=rna['rnaSequence']['sequence']
        assert seq and set(seq)<=set('ACGU') and desc==dict(name='rna_ligand',sequences=[dict(rnaSequence=dict(sequence=seq,count=1)),dict(ligand=dict(ligand='CCD_'+k,count=1))])
        random.seed(20270111);np.random.seed(20270111);torch.manual_seed(20270111)
        a=build_ligand(copy.deepcopy(lig))['atom_array']
        z=np.asarray(a.ref_pos,dtype=np.float32)
        assert z.shape==(len(a),3) and np.isfinite(z).all()
        h=hashlib.sha256(z.tobytes()+a.ref_mask.tobytes()+'|'.join(a.atom_name).encode()).hexdigest()
        data,atoms,_=ds.process_one(copy.deepcopy(desc))
        feat=data['input_feature_dict']
        assert len(feat['msa'])==1 and all(not torch.count_nonzero(v) for n,v in feat.items() if 'template' in n and 'mask' in n and torch.is_tensor(v))
        tokens=feat['atom_to_token_idx'].cpu().numpy()
        r=int((tokens<len(seq)).sum())
        assert all(seq[t]==b for t,b in zip(tokens[:r],atoms.res_name[:r]))
        assert len(atoms)-r==len(a)==len(graphs[k]['names']) and set(atoms.res_name[r:])=={k}
        assert list(atoms.atom_name[r:])==list(a.atom_name) and list(atoms.element[r:])==list(a.element)
        assert len(set(atoms.chain_id))==2 and len(set(atoms.chain_id[r:]))==1
        assert feat['ref_pos'].device.type=='cpu' and feat['ref_pos'].dtype==torch.float32 and torch.isfinite(feat['ref_pos']).all()
        mask=feat['ref_mask'][r:].cpu().numpy()
        assert np.array_equal(mask,a.ref_mask)
        names=list(map(str,a.atom_name))
        edges=[sorted((names[i-r],names[j-r])) for i,j,t in atoms.bonds.as_array() if i>=r and j>=r]
        assert not any((i>=r)!=(j>=r) for i,j,t in atoms.bonds.as_array())
        features[k]=dict(names=names,elements=list(map(str,a.element)),bonds=sorted(edges),ref_mask=mask.tolist(),w0_order_features_sha256=h,ref_conf_id=graphs[k]['ref_conf_id'],ref_conf_type='rdkit',n_rna=r,n_atoms=len(atoms))
        print(pdb,k,r,len(a),int((mask>0).sum()),h)
    assert not torch.cuda.is_initialized()
    save('graphs.json',graphs)
    save('features.json',features)
    paths=[*pinned,*[pro/f for f in ('protenix/data/inference/json_parser.py','protenix/data/inference/infer_dataloader.py','configs/configs_data.py','configs/configs_base.py','configs/configs_inference.py','configs/configs_model_type.py')]]
    with (D/'host.sha256').open('x') as out:
        for p in paths:print(sha(p),p,sep='  ',file=out)
if __name__=='__main__':main()
