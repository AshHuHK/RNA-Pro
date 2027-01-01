"""Independent P0a and b remeasurement from pinned W0 CPU coordinates, sampling spec and frozen potential.
No imports from A's runner, dose code, sampling helper or gate logic. Only the objective, kinematics and projector are used.
"""
from base69 import *
import torch as t
from rdkit import Chem
from collections import Counter
from itertools import chain
f=check(A/'frozen.sha256','9d3b311ee4221528784e637cfa74717b00c3cf8b07e3e4bc13461fe1a56ca18e')
for line in f.read_text().splitlines():
    h,name=line.split('  ',1);assert (A/name).resolve().parent==A;check(A/name,h)
B46=U/'lig_w0_triage'
check(B46/'lig_eval_core.py','557bd5dc8d337cc534acc23ef0bc5512f04c5c41e5e1eac1c77b5bb0dc18b48a')
sys.path[:0]=[str(A),str(B46)]
import lig_eval_core as L
import energy_iface as en,projection as pr
assert Path(en.__file__).parent==A and Path(pr.__file__).parent==A and L.D==B46
old=check(E/'hp3_w1_dev/score/reports/a48/poses.json','2ec4a057ee662c9c91371fc2e91b95f387e156b33f290ae00c4b61858a1bf193')
frozen={('w%02d'%(sorted(L.Q).index(r['target'])+1),r['w0_rank']):r for r in load(old) if r['version']=='raw' and r['base']=='v2'}
assert len(frozen)==24
F=t.float32;t.set_num_threads(1);t.set_default_dtype(F);t.use_deterministic_algorithms(True)
def fingerprint(x):return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def rng(*fields):
    seed=int.from_bytes(hashlib.sha256('|'.join(fields).encode()).digest()[:8],'big')
    return t.Generator(device='cpu').manual_seed(seed)
def rms(a):return (a.square().sum(-1).mean(-1)).sqrt()
def sample(key,domain,kind,kin,v):
    g=rng('IF4-P0-v1',key,domain,kind)
    def hat():
        y=t.randn((512,3),generator=g)
        return y/y.norm(dim=1,keepdim=True).clamp(min=1.e-6)
    x=t.zeros((512,6+kin.nrot))
    size=t.rand((512,1),generator=g)
    size[::2]*=.90;size[1::2]=size[1::2]*1.8+1.7
    x[:,:3]=hat()*size
    x[:,3:6]=hat()*t.rand((512,1),generator=g)*.42
    if kind=='flex':
        torsion=(t.rand((8,kin.nrot),generator=g)*2-1)*.44
        x[:,6:]=torsion[t.arange(512)//64]
    poses=kin.apply(v.expand(512,-1,-1),x)
    return poses,fingerprint(x)
def model(key,rank,domain):
    r=frozen[key,rank];k=r['target'];infile=E/'lig_w0_v2/results'/k/str(r['seed'])/'L0/raw.npz'
    y,v=L.reference(k);assert date(k)==r['release']
    x,u,_=L.pred(check(infile,r['raw_sha']),k,0)
    c1=sorted(p for p in x.keys()&y.keys() if p[1]=="C1'")
    a,b=(L.pts([z[i] for i in c1]) for z in [x,y])
    keep=np.linalg.norm(b[:,None]-v[None],axis=-1).min(1)<=10.
    if domain=='ref':
        u=L.align(a[keep],b[keep])(u);rec=y
    else:
        v=L.align(b[keep],a[keep])(v);rec=x
    names=sorted(rec);pos=t.from_numpy(L.pts([rec[h] for h in names]))
    u=t.from_numpy(u.copy());v=t.from_numpy(v.copy());chem=L.Q[k]['ccd']
    mol=L.graph(chem);perms=t.tensor(L.G[chem]['perms'],dtype=t.long)
    obj=en.Interface(L.Q[k]['seq'],names,pos,mol,u.clone())
    def error(ligand):return rms(ligand[:,perms]-v).min(-1).values
    assert abs(error(u[None]).item()-r['lrms'])<1.e-4
    return obj,pos,u,v,error,Chem.GetDistanceMatrix(mol)>2
def partial(x,y):
    return t.autograd.grad(y.sum(),x,retain_graph=True)[0]
def vectorfield(obj,x,flex,noise):
    with t.enable_grad():
        y=x.clone().requires_grad_()
        terms=obj.terms(y)
        rep=-partial(y,terms['R']+terms['V']+terms['I'])
        g={l:partial(y,terms[l]) for l in 'HJPSOBC'}
        vec={}
        for name,hb,stack in zip(en.ARMS[:4],'HJHH','PPSO'):
            vec[name]=rep+g['B']*.25+g[hb]+g[stack]
        vec['NonSpec_Compress']=rep+g['C']*4.
        vec['RepulsionOnly']=rep
        vec.update(Reverse=-vec['TrueForce'],Random=noise,noH=rep+.25*g['B']+g['P'],noP=rep+.25*g['B']+g['H'])
        assert all(t.isfinite(v).all() for v in vec.values())
    return pr.project(obj.kin,x,vec,flex)
def measure(obj,q,x):
    param=q.clone();param[:,:3]=0.;param[:,6:]=0.
    rot=rms(obj.kin.apply(x,param)-x)
    param=q.clone();param[:,:6]=0.
    return dict(Drotation=rot,Dtorsion=rms(obj.kin.apply(x,param)-x),Dtrans=q[:,:3].norm(dim=-1))
def energies(c):
    base=c['R']+c['V']+c['I']
    result={arm:base-c[h]-c[p]-.25*c['B'] for arm,h,p in zip(en.ARMS[:4],'HJHH','PPSO')}
    return dict(result,RepulsionOnly=base,NonSpec_Compress=base-4.*c['C'])
def hard_count(y,r,mask):
    cross=t.cdist(y,r,compute_mode='donot_use_mm_for_euclid_dist').amin((1,2))
    intra=t.cdist(y,y,compute_mode='donot_use_mm_for_euclid_dist')[:,mask].amin(1)
    return t.minimum(cross,intra)<2.
def doses(arm,y,x):
    zero=y[{'J_perm_DA':'noH','J_shift_stack':'noP','J_ortho_stack':'noP'}.get(arm,'RepulsionOnly')]
    d=y[arm]-x
    return dict(D=rms(d),Datt=rms(y[arm]-y['RepulsionOnly']),Dpart=rms(y[arm]-zero),Dpart_true=rms(y['TrueForce']-zero),
                part_gap=rms((y[arm]-zero)-(y['TrueForce']-zero)),max_move=d.norm(dim=-1).amax(1))
@t.no_grad()
def run(key,phase):
    stop()
    root=A/'diagnostic'
    serial=(phase+key)
    inp=root/(serial+'.tsv');manifest=root/(serial+'.jsonl')
    left=iter(map(json.loads,manifest.read_text().splitlines()))
    counts=Counter();errors=Counter();maximum=Counter();bad=[]
    def compare(r,fields):
        assert set(fields)==set(r),(set(fields)^set(r))
        counts['arm_rows']+=1
        for k,expected in fields.items():
            counts['fields']+=1
            if isinstance(expected,str):assert r[k]==expected;continue
            v=float(r[k]);diff=abs(v-float(expected));assert math.isfinite(diff)
            if diff:
                errors[k]+=1;maximum[k]=max(maximum[k],diff)
                if len(bad)<5:bad.append([r['id'],r['domain'],r['kind'],r['idx'],r['arm'],k,v,float(expected)])
    with inp.open() as f:
        data=iter(csv.DictReader(f,delimiter='\t'))
        for dom,rank in ([('ref',1),('pred',1)] if phase=='a' else [('pred',i) for i in [1,2,3]]):
            obj,rec,u,v,err,mask=model(key,rank,dom);keep=fingerprint(rec)
            levels=['real']+(['crystal'] if phase=='a' else [])
            if rank==1:levels+=['rigid']+(['flex'] if obj.kin.nrot else [])
            for kind in levels:
                m=next(left);r=frozen[key,rank]
                assert (m['id'],m['key'],m['domain'],m['rank'],m['kind'],m['raw_sha'])==(key,r['target'],dom,rank,kind,r['raw_sha'])
                assert m['input_sha']==fingerprint(u) and m['receptor']==keep
                if kind in ('real','crystal'):
                    p=(u if kind=='real' else v)[None];ind=t.tensor([rank if kind=='real' else 0])
                else:
                    p,tape=sample(key,dom,kind,obj.kin,v)
                    assert m['tape']==tape;ind=t.arange(512);counts['tapes']+=1
                    if phase=='b':
                        inside=(err(p)>=2.)&(err(p)<4.)
                        ind,p=ind[inside],p[inside]
                assert m['eligible']==len(p) and m['pose_fingerprint']==fingerprint(p)
                counts['poses']+=len(p)
                noise=t.randn(p.shape,generator=rng('IF4-P0-random',key,kind,str(rank)))
                if phase=='b':assert m['random_sha']==fingerprint(noise)
                for start in range(0,len(p),32):
                    stop()
                    x=p[start:start+32];L0=err(x)
                    stats=obj.terms(x);score=energies(stats)
                    assert t.equal(stats['hard'],hard_count(x,rec,mask))
                    extra={}
                    arms=en.ARMS
                    if phase=='b':
                        y,params,amp=vectorfield(obj,x,kind!='rigid',noise[start:start+32])
                        arms+=('Reverse','Random')
                        for ai,arm in enumerate(arms):
                            d=doses(arm,y,x);d.update(measure(obj,params[arm],x))
                            lr=err(y[arm]);new=obj.terms(y[arm]);scores=energies(new)
                            assert t.equal(new['hard'],hard_count(y[arm],rec,mask))
                            d.update(accepted=d['D']>1.e-7,dl=lr-L0,after_lrms=lr,hard_after=new['hard'],projected_force=amp[ai],
                                   E_after=scores.get(arm,scores['TrueForce']),I_after=new['I'],minimum_after=new['minimum'],
                                   contacts_after=new['contacts'],density_after=new['density'],true_E_after=scores['TrueForce'],rna_move=t.zeros_like(lr))
                            extra[arm]=d
                    assert fingerprint(rec)==keep
                    batch={}
                    for arm in arms:
                        values=dict(stats,lrms=L0,E=score.get(arm,score['TrueForce']),**extra.get(arm,{}))
                        batch[arm]={k:v.tolist() for k,v in values.items()}
                    for j,i in enumerate(ind[start:start+len(x)].tolist()):
                        for arm in arms:
                            fields=dict(id=key,domain=dom,kind=kind,idx=i,strain=i//64 if kind=='flex' else 0,arm=arm)
                            fields.update({k:group[j] for k,group in batch[arm].items()})
                            compare(next(data),fields)
        assert next(data,None) is None and next(left,None) is None
    result=dict(id=key,phase=phase,sha=sha(inp),meta=sha(manifest),counts=counts,errors=errors,max_delta=maximum,examples=bad)
    print(serial,counts,maximum,flush=True)
    put(D/'recheck'/(serial+'.json'),result)
if __name__=='__main__':
    for k in sys.argv[1:]:
        assert re.fullmatch('w0[1-8]',k)
        for phase in 'ab':
            if not (D/'recheck'/(phase+k+'.json')).exists():run(k,phase)
