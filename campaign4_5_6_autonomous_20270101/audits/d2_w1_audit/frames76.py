"""Reconstruct A candidates' underlying coordinates through B73/B69 archived readers."""
from base76 import *
import torch as t
from rdkit import Chem
import pickle
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
assert os.environ['NVIDIA_TF32_OVERRIDE']=='0'
t.set_num_threads(1);t.set_default_dtype(t.float32);t.use_deterministic_algorithms(True)
t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
t.backends.cuda.enable_flash_sdp(False);t.backends.cuda.enable_mem_efficient_sdp(False);t.backends.cuda.enable_math_sdp(True)
def digest(y):return hashlib.sha256(y.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def locks(p,h=None):
    if h:check(p,h)
    lines=p.read_text().splitlines()
    for line in lines:
        a,n=line.split('  ',1);f=(p.parent/n).resolve()
        assert f.is_relative_to(T) and f.is_file()
        check(f,a)
    return len(lines)
locks(A/'pool.lock','53c222e4b6c6aca368001ecb87f7eb271c218414a57527ea3a29cbea0f4968d2')
check(B73/'SHA256SUMS','4022204d0f0f9c4b97c85786991fa6d2612ff259094e4a62a478e1a36005d891')
check(B69/'SHA256SUMS','4e537f5fa0c733053e4dfe56827d52b271eb1f3a57582ce1e7ac3e8dd74b19b0')
sys.path[:0]=list(map(str,[B69,B73,B68]))
import samples73 as old
# B55 imports its B52 common helpers. Isolate that module from the IF4 projector.
assert Path(sys.modules['common'].__file__).parent==U/'lig_w2_audit'
b52_common=sys.modules.pop('common')
import replay as prior
assert Path(sys.modules['common'].__file__).parent==B68 and prior.pr.t is t
from kinematics import Kinematics
assert prior.D==B69 and old.D==B73
groups={r['name']:r for r in read(A/'groups.tsv')}
pd={t['id']:t for t in read(A72/'train.tsv')+read(A72/'internal_dev.tsv') if t['stream']=='RNA'}
def splits():
    part=read(B73/'partition_capacity.tsv')
    panel=read(check(U/'if4_b66_review/pool.tsv','242080042c5f60ac8bec6b919e8f932f79433b44cbaaa5b0db94d442a8599618'))
    wm={r['target']:int(r['v4_top'])==0 for r in panel if r['panel']=='W0' and r['base']=='v2'}
    ids=set();report={}
    for sn,pfx in [('train','t'),('dev','d'),('w0','w')]:
        def eligible(stage):
            row,=[r for r in part if r['stream']=='pure' and r['partition'].lower()==sn and r['stage']==stage]
            return set(json.loads(row['members']))
        if sn=='w0':valid=set(wm);joint=set()
        else:valid=eligible('clean');joint=eligible('post20_joint_clean')
        assert not ids&valid;ids|=valid
        for i,k in enumerate(sorted(valid),1):
            name=pfx+str(i).zfill(2);f=k if sn=='w0' else pd[k]['block']
            assert groups[name]==dict(name=name,key=k,split=sn,block=f,joint=str(k in joint),wrong=str(bool(wm.get(k,False))))
        report[sn]=dict(n=len(valid),blocks=len({groups[n]['block'] for n in groups if groups[n]['split']==sn}),
            joint=len(joint),joint_blocks=len({pd[k]['block'] for k in joint}))
    assert len(ids)==len(groups)==41 and len(wm)==8 and sum(wm.values())==5
    return report
@lru_cache(None)
def graphdb():
    p=Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif.rdkit_mol.pkl'
    check(p,'d1cfb71f5993a3ebea7c47877022d7f597bbfbaf86e28a4770e957da6c50cd35')
    with p.open('rb') as inp:src=pickle.load(inp)
    out={}
    for c in {pd[r['key']]['ccd'] for r in groups.values() if r['split']!='w0'}:
        item=src[c];m=Chem.Mol(item);m.RemoveAllConformers()
        names=[n for n,j in sorted(item.atom_map.items(),key=lambda t:t[1]) if m.GetAtomWithIdx(j).GetAtomicNum()>1]
        Chem.SanitizeMol(m);m=Chem.RemoveAllHs(m);Chem.AssignStereochemistry(m,cleanIt=True,force=True)
        assert dict(zip(names,[a.GetSymbol().upper() for a in m.GetAtoms()],strict=True))==old.chem[c]['atoms']
        assert m.GetNumConformers()==0
        out[c]=(m,names)
    return out
@lru_cache(60)
def frame(name,domain='ref',rank=1):
    stop();row=groups[name];k=row['key']
    if row['split']=='w0':
        assert prior.frozen[name,rank]['target']==k
        obj,rx,u,v,err,mask=prior.model(name,rank,domain)
        L=prior.L;ccd=L.Q[k]['ccd'];m=L.graph(ccd)
        if domain=='ref':r=L.reference(k)[0]
        else:
            seed=prior.frozen[name,rank]['seed']
            r=L.pred(E/'lig_w0_v2/results'/k/str(seed)/'L0/raw.npz',k,0)[0]
        assert t.equal(t.from_numpy(L.pts([r[i] for i in sorted(r)])),rx)
        chains=[(L.Q[k]['seq'],sorted(r),rx)];v=v[None];u=u[None]
    else:
        assert domain=='ref' and rank==1
        h=pd[k];check(path(k),h['sha256']);b,ent,ra,p,l,ops=old.view(k);assert not p
        assert days[k]==[h['date']] and h['date']<='2021-09-30'
        raw,partial=old.xt.atomdata(b);chains=[];vs=[];m,names=graphdb()[h['ccd']]
        def place(a,o,keys):
            R,tv=ops[o]
            return t.from_numpy(np.asarray([raw[a][z][0] for z in keys],np.float32)@R.astype(np.float32).T+tv.astype(np.float32))
        for a,j,s in ra:
            keys=sorted(raw[a]);chains.append((s,keys,place(a,j,keys)))
        for a,j,c in l:
            assert c==h['ccd'] and not partial[a] and len(raw[a])==len(names)
            vs.append(place(a,j,[(0,n) for n in names]))
        assert [t0 for t0,key,xx in chains]==h['seq'].split(',') and len(vs)==int(h['copies'])
        u=v=t.stack(vs)
    perms=t.tensor(m.GetSubstructMatches(m,uniquify=False,useChirality=True,maxMatches=10001))
    assert 1<=len(perms)<=10000
    return dict(chains=chains,v=v,anchor=u,mol=m,perms=perms)
def receptor(fr):return t.cat([z[2] for z in fr['chains']])
def numbered(*fields):return int.from_bytes(hashlib.sha256('|'.join(fields).encode()).digest()[:8],'big')
def tape_rng(*fields):return t.Generator(device='cpu').manual_seed(numbered(*fields))
if __name__=='__main__':
    print(splits())
    for g in ('coverage','train'):
        for r in read(A/(g+'_anchors.tsv')):
            name,d,rank=r['name'],r['domain'],int(r['rank'])
            f=frame(name,d,max(1,rank));x=f['anchor' if rank else 'v']
            assert digest(x)==r['ligand'] and digest(receptor(f))==r['receptor'],(name,d,rank,digest(x),digest(receptor(f)))
        print(g,'PASS')
