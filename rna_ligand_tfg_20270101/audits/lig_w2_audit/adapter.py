"""Supplement only. Frozen v3.0 energy, solver and rollback, with an RNA-only coordinate view. Never counted as a successful unadapted run."""
from common import *
from concurrent.futures import ProcessPoolExecutor
for k,v in [('NVIDIA_TF32_OVERRIDE','0'),('CUBLAS_WORKSPACE_CONFIG',':4096:8'),('LAYERNORM_TYPE','torch')]:os.environ[k]=v
Z=X/'ion_sensitivity'
def guard(e,a):
    if e!='open' or not isinstance(a[0],(str,bytes)):return
    p=Path(os.path.abspath(os.fsdecode(a[0])))
    if p.suffix.lower() in {'.pdb','.cif','.parquet','.mmcif'}:raise PermissionError(p)
    if not p.is_relative_to(T):return
    if p in (I/'ion_inputs.tsv',X/'rank_ion.json',C/'hpolish_v3.py',X.parent/'b06_p0_and_kernel_audit/ccd.json',X.parent/'b12_w1b_audit/ideal_signs.json'):return
    if p.is_relative_to(I/'results') and p.name=='raw.npz':return
    if not p.is_relative_to(Z) and not p.is_relative_to(X/'runtime'):raise PermissionError(p)
sys.addaudithook(guard)
assert sha(C/'hpolish_v3.py')=='d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6'
sys.path.insert(0,str(C))
import hpolish_v3 as H
from rdkit import Chem
BOND=load(X.parent/'b06_p0_and_kernel_audit/ccd.json')['atoms']
IDEAL=load(X.parent/'b12_w1b_audit/ideal_signs.json')
SEQ={r['id']:r['seq'] for r in read(I/'ion_inputs.tsv')}
torch=H.torch
class RNAView(H.Geometry):
    def xyz(self,u):
        assert self.m==0
        return self.ref+H.clamp_norm(u[:self.r],H.CAP)
    def check(self,x,chemical):
        assert chemical is None and self.m==0 and x.dtype==H.F and torch.isfinite(x).all()
        b=H.dist(x,self.bonds);l=H.dist(x,self.links);v=H.volume(x,self.quads)
        rr=H.dist(x,self.rr);d=H.length(x-self.ref)
        ri=H.length(x[:,None,:]-self.ions[None,:,:]).flatten()
        ii=H.dist(self.ions,torch.triu_indices(len(self.ions),len(self.ions),offset=1))
        a=torch.cat([rr,ri,ii])
        report=dict(nb15=int((a<1.5).sum()),nb20=int((a<2).sum()),rr_min=float(rr.min()) if len(rr) else None,
              narrow=int(((l<1.52)|(l>1.70)).sum()),link_bad=int(((l<1.3)|(l>2)).sum()),
              bond_bad=int(((b<1)|(b>2)).sum()),flipped=int((v*self.sign<=0).sum()),max_move=float(d.max()),
              ll_min=None,rl_pb_margin=None,lig_internal_delta_max=0.,lig_move=0.,pb_status='NOT_APPLICABLE')
        report['safe']=not any(report[f] for f in ('nb20','link_bad','bond_bad','flipped'))
        return report
def one(item):
    stop();k=item['target'];a=item['arm'];n=2*int(a=='RNA_MG2');seq=SEQ[k]
    source=I/'results'/k/str(item['seed'])/a/'raw.npz'
    assert sha(source)==item['raw_sha']
    with np.load(source,allow_pickle=False) as f:z=dict(f)
    r=len(z['token'])-n;v=z['xyz'][0];assert len(v)==r+n
    assert (z['token'][:r]<len(seq)).all() and (z['token'][r:]>=len(seq)).all()
    def solve():
        g=RNAView(v[:r],seq,z['token'][:r],z['atom_name'][:r],z['element'][:r],BOND,IDEAL,Chem.Mol())
        g.ions=torch.from_numpy(v[r:].copy())
        assert g.m==0 and g.rr.shape[1]==g.pairs.shape[1]
        return H.polish(g,None)
    xx,yy,w=solve();a1,b1,w1=solve()
    assert eq(xx,a1) and eq(yy,b1) and w==w1
    root=Z/k/str(item['seed'])
    w.update(source=item['raw_sha'],scope='sensitivity_only_fixed_Mg_RNA_energy',frozen_solver=True,unadapted_v3=False)
    for tag,out in [('fixed_budget',xx),('with_rollback',yy)]:
        dest=root/tag/a;dest.mkdir(parents=True)
        xyz=np.concatenate([out,v[r:]],0)[None]
        assert eq(xyz[0,r:],v[r:]) and np.isfinite(xyz).all()
        if tag=='with_rollback' and (w['skipped'] or w['rollback']):assert eq(xyz,z['xyz'])
        q=dest/'raw.npz';np.savez(q,**dict(z,xyz=xyz));w[tag+'_sha']=sha(q)
    put(root/('status_'+a+'.json'),w)
    return [k,item['seed'],a,w['skipped'],w['rollback'],w['why']]
if __name__=='__main__':
    Z.mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ans in pool.map(one,load(X/'rank_ion.json')['ranks']):print(*ans)
