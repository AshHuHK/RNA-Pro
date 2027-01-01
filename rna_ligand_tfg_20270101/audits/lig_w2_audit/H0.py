"""Can the frozen HpolishV3 representation express an absent organic ligand? Test without creating dummy atoms."""
from common import *
for key,value in [('NVIDIA_TF32_OVERRIDE','0'),('LAYERNORM_TYPE','torch'),('CUBLAS_WORKSPACE_CONFIG',':4096:8')]:os.environ[key]=value
assert sha(C/'hpolish_v3.py')==sha(A48/'hpolish_v3.py')=='d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6'
sys.path.insert(0,str(C))
import hpolish_v3 as H
from rdkit import Chem
bonds=load(X.parent/'b06_p0_and_kernel_audit/ccd.json')['atoms'];ideal=load(X.parent/'b12_w1b_audit/ideal_signs.json')
k=read(I/'ion_inputs.tsv')[0]
report={}
for a in ['RNA','RNA_MG2']:
    p=I/'results'/k['id']/'20270111'/a
    verify(p)
    with np.load(p/'raw.npz',allow_pickle=False) as z:
        args=[z['xyz'][0],k['seq'],z['token'],z['atom_name'],z['element'],bonds,ideal,Chem.Mol()]
        def no_ligand(x):raise ValueError('no organic ligand for PB dock')
        try:
            g=H.Geometry(*args)
            print('constructor OK',a,g.r,g.m)
            # Check the exact energy/parameterization prior to any chemistry callback.
            u=H.torch.zeros((g.r+1,3),dtype=H.F,requires_grad=True)
            energy=g.energy(u,24);energy.backward()
            report[a]=dict(constructed=True,m=g.m,gradient_finite=bool(H.torch.isfinite(u.grad).all()))
            if not g.m:
                try:H.dist(g.ref,g.lig_all).abs().max()
                except RuntimeError as e:report[a]['empty_max']=str(e)
            try:g.check(g.ref,no_ligand)
            except Exception as e:report[a]['dock_unavailable']=str(e)
        except Exception as e:report[a]=dict(constructed=False,error=type(e).__name__,message=str(e))
print(report)
put(X/'H0.json',report)
