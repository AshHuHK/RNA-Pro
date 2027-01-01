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
    cfg.dump_dir,cfg.input_json_path=str(D/'tmp'),str(D/'tmp'/'cpu_inputs.json')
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
from input_xray import describe_xray
import csv
AA=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),'ARNDCQEGHILKMFPSTWYV',strict=True))
def check_input(ds,row,desc,graphs):
    pdb=row['id']; k=row['ccd']; res=graphs[k]
    assert desc==describe_xray(row)
    seed=20270121
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    data,atoms,_=ds.process_one(copy.deepcopy(desc))
    feat=data['input_feature_dict']
    assert len(feat['msa'])==1 and all(not torch.count_nonzero(v) for n,v in feat.items() if 'template' in n and 'mask' in n and torch.is_tensor(v))
    assert feat['ref_pos'].device.type=='cpu' and feat['ref_pos'].dtype==torch.float32 and torch.isfinite(feat['ref_pos']).all()
    assert not (set(atoms.element)&{'H','D'})
    token=feat['atom_to_token_idx'].cpu().numpy()
    mask=feat['ref_mask'].cpu().numpy()
    labels=list(dict.fromkeys(atoms.chain_id))
    units=[('RNA',s) for s in row['seq'].split(',')]+[('protein',s) for s in row['protein'].split(',') if s]+[('ligand',k)]*int(row['n_lig'])
    assert len(units)==len(labels)
    chains=[];offset=0;start=0
    bonds=atoms.bonds.as_array()
    assert all(atoms.chain_id[i]==atoms.chain_id[j] for i,j,t in bonds)
    for chain,(kind,seq) in zip(labels,units,strict=True):
        indices=np.where(atoms.chain_id==chain)[0]
        end=offset+len(indices)
        assert list(indices)==list(range(offset,end))
        sliced=atoms[offset:end]; toks=token[offset:end]
        n=len(res['names']) if kind=='ligand' else len(seq)
        assert np.array_equal(np.unique(toks),np.arange(start,start+n))
        nmask=int((mask[offset:end]>0).sum())
        if kind=='ligand':
            assert len(indices)==n==nmask and set(sliced.res_name)=={k}
            assert list(sliced.atom_name)==res['names']
            assert [str(s).upper() for s in sliced.element]==[s.upper() for s in res['elements']]
            edges=sorted(sorted([str(atoms.atom_name[i]),str(atoms.atom_name[j])]) for i,j,t in bonds if offset<=i<end)
            assert edges==ligands[k]['bonds']
        else:
            assert all((AA[r] if kind=='protein' else r)==seq[t-start] for t,r in zip(toks,sliced.res_name))
            assert np.array_equal(toks-start+1,sliced.res_id)
        print(pdb,kind,str(chain),'atoms',offset,end,'tokens',start,start+n,'mask',nmask)
        chains.append(dict(chain=str(chain),kind=kind,atoms=[offset,end],tokens=[start,start+n],mask=nmask))
        offset=end;start+=n
    arrays={k:np.asarray(getattr(atoms,k),dtype='U') for k in ('atom_name','res_name','chain_id','element')}
    arrays.update(res_id=np.asarray(atoms.res_id,dtype=np.int64),token=token.astype('int64'))
    return dict(chains=chains,atoms=len(atoms),tokens=start,atom_sha={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()})
def main():
    global ligands
    print('versions',sys.version,torch.__version__,rdBase.rdkitVersion)
    filename=sys.argv[1]
    assert filename.isalnum()
    out=D/filename;out.mkdir()
    rows=list(csv.DictReader((D/(filename+'.tsv')).open(),delimiter='\t'))
    descriptors=[describe_xray(row) for row in rows]
    inputs=D/'tmp'/'cpu_inputs.json'
    inputs.write_text(json.dumps(descriptors,sort_keys=True))
    ds=InferenceDataset(cfg())
    assert not ds.use_msa and not ds.use_rna_msa and not ds.use_template and not ds.esm_enable
    assert all(allowed[r['id']]==r['ccd'] for r in rows)
    graphs={};ligands={}
    codes=sorted(set(allowed.values())-({"FH8"} if filename=="priority" else set()))
    for k in codes:
        try:
            g=graph(k)
            a=build_ligand({'ligand':dict(ligand='CCD_'+k,count=1)})['atom_array']
            assert list(a.atom_name)==g['names'] and list(map(str.upper,a.element))==list(map(str.upper,g['elements']))
            assert np.isfinite(a.ref_pos).all()
            edges=sorted(sorted([str(a.atom_name[i]),str(a.atom_name[j])]) for i,j,t in a.bonds.as_array())
            mol=Chem.Mol(bytes.fromhex(g['graph']))
            assert edges==sorted(sorted([g['names'][b.GetBeginAtomIdx()],g['names'][b.GetEndAtomIdx()]]) for b in mol.GetBonds())
            assert mol.GetNumConformers()==0 and mol.GetNumAtoms()==mol.GetNumHeavyAtoms()==len(a)
            graphs[k]=g
            ligands[k]=dict(bonds=edges,ref_mask=a.ref_mask.tolist())
            print('mask',k,len(a),int((a.ref_mask>0).sum()))
        except Exception as e:
            import traceback
            print('CCD failure',k,repr(e))
            traceback.print_exc()
    save(out/'graphs.json',graphs);save(out/'ligands.json',ligands)
    results={}
    for row,desc in zip(rows,ds.inputs,strict=True):
        try:results[row['id']]=check_input(ds,row,desc,graphs)
        except Exception as e:
            import traceback
            print('descriptor failure',row['id'],repr(e))
            traceback.print_exc()
    save(out/'features.json',results)
    assert not torch.cuda.is_initialized()
    paths=[*pinned,*[pro/f for f in ('protenix/data/inference/json_parser.py','protenix/data/inference/json_to_feature.py','protenix/data/inference/infer_dataloader.py','configs/configs_data.py','configs/configs_base.py','configs/configs_inference.py','configs/configs_model_type.py')]]
    with (out/'host.sha256').open('x') as fp:
        for p in paths:print(sha(p),p,sep='  ',file=fp)
    assert len(results)==len(rows) and set(graphs)==set(codes)
if __name__=='__main__':main()
