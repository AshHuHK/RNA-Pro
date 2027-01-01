"""Independently rebuild the per-atom input prefix on CPU using only the sequence/CCD whitelist."""
import csv,sys,os,random,json,hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[1]
PRO=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
sys.path.insert(0,str(PRO))
from protenix.data.inference.infer_dataloader import SampleDictToFeatures
import torch,numpy as np
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
roster=HERE/'confirm_inputs.tsv'
assert hashlib.sha256(roster.read_bytes()).hexdigest()=='84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'
records=[]
keys=['ref_pos','ref_mask','ref_element','ref_charge','ref_space_uid','ref_atom_name_chars','atom_to_token_idx']
def digest(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
with roster.open() as inp:
    for row in csv.DictReader(inp,delimiter='\t'):
        for seed in range(20270111,20270114):
            for arm in ('L0',):
                desc=dict(name='rna_ligand',sequences=[{'rnaSequence':dict(sequence=row['seq'],count=1)},
                                  {'ligand':dict(ligand='CCD_'+row['ccd'],count=1)}])
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                feat,atoms,tokens=SampleDictToFeatures(desc,extract_features_for_tfg=False).get_feature_dict()
                assert feat['ref_pos'].dtype==torch.float32 and torch.isfinite(feat['ref_pos']).all()
                hashes={k:digest(feat[k]) for k in keys}
                records.append(dict(name=row['id'],seed=seed,arm=arm,**hashes))
print('confirmed independent CPU prefix fields',keys,len(records))
with (HERE/'input_hashes.json').open('x') as f:json.dump(records,f,sort_keys=True)
