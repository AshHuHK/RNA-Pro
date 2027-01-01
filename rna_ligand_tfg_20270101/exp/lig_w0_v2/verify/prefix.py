"""Independently rebuild the per-atom input prefix on CPU using only the sequence/CCD whitelist."""
import csv,sys,os,random,json,hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[2]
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
roster=TEAM/'audits/lig_b43_review/w0_inputs.tsv'
assert hashlib.sha256(roster.read_bytes()).hexdigest()=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
records=[]
keys=['ref_pos','ref_mask','ref_element','ref_charge','ref_space_uid','ref_atom_name_chars','atom_to_token_idx']
def digest(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
with roster.open() as inp:
    for row in csv.DictReader(inp,delimiter='\t'):
        for seed in range(20270101,20270104):
            for arm in ('L0','L0_MG2'):
                desc=dict(name='rna_ligand',sequences=[{'rnaSequence':dict(sequence=row['seq'],count=1)},
                                  {'ligand':dict(ligand='CCD_'+row['ccd'],count=1)}])
                if arm=='L0_MG2':desc['sequences'].append({'ion':dict(ion='MG',count=2)})
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                feat,atoms,tokens=SampleDictToFeatures(desc,extract_features_for_tfg=False).get_feature_dict()
                assert feat['ref_pos'].dtype==torch.float32 and torch.isfinite(feat['ref_pos']).all()
                hashes={k:digest(feat[k]) for k in keys}
                if arm=='L0':
                    base=hashes
                else:
                    assert all(digest(feat[k][:-2])==base[k] for k in keys),(seed,row['id'])
                records.append(dict(name=row['id'],seed=seed,arm=arm,**hashes))
print('confirmed independent CPU prefix fields',keys,len(records))
with (HERE/'input_hashes.json').open('x') as f:json.dump(records,f,sort_keys=True)
