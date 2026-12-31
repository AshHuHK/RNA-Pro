"""Read-only CPU stress test. Extra static steps are never scored as pilot samples."""
from source_checks import AD,checked,load,IDX,sha,np,T,B9,json,SEEDS,verify
import sys,os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from types import SimpleNamespace
sys.path[:0]=[str(AD/'src'),str(T.parent/'work_v3_multimodal_tfg_20261225/shared_engine')]
import torch,safe7
from distortion import anatomy
torch.set_num_threads(1)
safe7.core.lock_fp32_deterministic()
def check(name,tag):
    s=SEEDS[0]
    p=AD/'results'/name/str(s)/tag
    checked(p)
    f=p/'polished.npz'
    with np.load(f) as data:
        xyz=torch.from_numpy(data['xyz'])
        tok=torch.from_numpy(data['token'])
        atom=SimpleNamespace(**{k:data[k] for k in ['atom_name','res_name','chain_id']})
    top=safe7.topology({'s_inputs':xyz,'input_feature_dict':{'atom_to_token_idx':tok}},atom,IDX[name]['seq'])
    assert xyz.dtype==torch.float32 and xyz.device.type=='cpu'
    h=load(p/'meta.json')['polished']
    ids={(int(i),a):k for k,(i,a) in enumerate(zip(tok,atom.atom_name))}
    bonds,pairs=anatomy(name,f)
    rec=dict(id=name,arm=tag,sha=sha(f),bonds=[[*k,x] for k,x in bonds.items() if not 1<=x<=2],pairs=pairs,steps=[])
    for step in range(44):
        if step in (0,1,5,10,43):
            m=safe7.safety(xyz,top)
            assert step or all(h[k]==v for k,v in m.items() if type(v)!=float)
            distances=[float((xyz[0,ids[i,a]]-xyz[0,ids[j,b]]).norm()) for i,a,j,b,d in pairs]
            rec['steps'].append(dict(i=step,safety=m,initial_clash_distances=distances))
        if step<43:xyz,_=safe7.polish(xyz,top)
    return rec
if __name__=='__main__':
    vals=[check(k,tag) for k,tag in [('7Q48','Arm2_G4Dir_b14'),('7Q48','Arm1_C1Undir_b25'),('7SXP','Arm_RepairOnly_b00')]]
    for r in vals:
        print(r['id'],r['arm'],r['pairs'],r['bonds'],
              [(s['i'],s['safety']['clash_lt20'],s['safety']['ccd_bond_outliers'],round(s['safety']['ccd_min'],4),s['initial_clash_distances']) for s in r['steps']])
    (B9/'tail_stress.json').write_text(json.dumps(vals,indent=1,allow_nan=False)+'\n')
