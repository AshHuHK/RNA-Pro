"""Gate 0 and paired B=1 replay. Default invocation runs the gate only."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
TEAM=HERE.parents[2]
from roster import *
from confidence_v2 import native_confidence
sys.path.append(str(TEAM/"exp/w1_pilot/src"))
V2=TEAM/'exp/w1b_g4_v2'
V3=TEAM/'exp/w1c_synergy_and_restart'
sys.path.append(str(V2/'src'))
from safe7_v2 import topology,polish,safety
sys.path.append(str(TEAM/"exp/w1_g4_tfg"))
sys.path.append(str(V3/'src'))
from loop_c import replay

FIRST=20261240

def guard(path):
    manifest=path/'SHA256SUMS'
    lines=manifest.read_text().splitlines()
    assert len(lines)>0
    for row in lines:
        h,k=row.split('  ',1)
        assert file_sha(path/k)==h,k
    return file_sha(manifest)

@torch.no_grad()
def capture_entity(net,name,seed,entity,root):
    check_stop()
    root.mkdir(parents=True,exist_ok=True)
    seq=sequences()[name]
    desc=describe(name,seq)
    assert entity in ('RNA','K2','LI2')
    if entity!='RNA':desc['sequences'].append({'ion':{'ion':entity[:-1],'count':2}})
    ip=root/(entity+'_input.json')
    if ip.exists():assert json.loads(ip.read_text())==[desc]
    else:write(ip,[desc])
    net.configs.input_json_path=str(ip)
    kw,atoms,info,z=capture_z(net,desc,seed)
    a=topology(kw,atoms,seq)
    assert a.n_ions==(0 if entity=='RNA' else 2)
    assert all(e.upper()==entity[:-1] for e in atoms.element[a.n_rna:])
    info.update(model=NAME,c_z=net.configs.c_z,name=name,seed=seed,entity=entity,seq_sha=__import__('hashlib').sha256(seq.encode()).hexdigest())
    return kw,atoms,info,z,a,seq

def save_tape(p,tape):
    if not p.exists():np.savez(p,**{k:v.cpu().numpy() for k,v in tape.items()})
    loaded=read_tape(p)
    assert loaded.keys()==tape.keys() and all(identical(loaded[k],v) for k,v in tape.items())
    return file_sha(p)

class Tail:
    """Shadow the unmodified trajectory with a polished branch for t < 1.2."""
    def __init__(self,kw,tape,a,enabled):
        self.kw,self.tape,self.a,self.enabled=kw,tape,a,enabled
        self.last=None
        self.logs=[]
        self.args={k:v for k,v in kw.items() if k not in ('denoise_net','N_sample','noise_schedule')}

    @torch.no_grad()
    def __call__(self,raw,i):
        if self.last is None:
            candidate=raw.clone()
        else:
            t=self.tape
            x=self.last
            r=t['rotation'][i][:,None].expand(-1,x.shape[1],-1,-1)
            x=rot_vec_mul(r=r,t=x-x.mean(-2,keepdim=True))+t['translation'][i]
            prev,nxt=t['schedule'][i:i+2]
            th=prev*(1.8 if float(nxt)>1. else 1.)
            x=x+1.003*(th**2-prev**2).sqrt()*t['eps'][i]
            y=self.kw['denoise_net'](x_noisy=x,t_hat_noise_level=th.expand(x.shape[0]),
                                     chunk_size=None,**self.args)
            candidate=core.stock_step(x,y,th,nxt)
        assert torch.isfinite(candidate).all()
        if self.enabled:
            self.last,log=polish(candidate,self.a)
        else:
            assert identical(candidate,raw)
            self.last,log=candidate,dict(exact=True)
        self.logs.append(dict(i=i,**log))
        return raw

class NullForce:
    def __init__(self):self.calls=0
    def __call__(self,y,t):
        self.calls+=1
        return torch.zeros_like(y)

@torch.no_grad()
def paired(net,ctx,tape,force,meta,out):
    kw,atoms,_,z,a,seq=ctx
    n=a.n_rna
    tail=Tail(kw,tape,a,True)
    start=tick()
    raw,log=replay(kw,tape,force=force,after=tail,eff_amp=meta['eff_amp'])
    elapsed=tick()-start
    assert len(tail.logs)==log['tail_slots']==40 and log['updates']==200
    expected=66 if force is not None else 0
    assert log['vjps']==len(log['steps'])==expected
    assert not any(r['pass2'] for r in log['steps'])
    write(out/'step_stats.json',log.pop('steps'))
    meta.update(log,elapsed_s=elapsed)
    write(out/'tail.json',tail.logs)
    if force is not None:
        assert len(force.logs)==expected
        write(out/'forces.json',force.logs)
    for label,coords in [('raw',raw),('polished',tail.last)]:
        assert coords.dtype==torch.float32 and torch.isfinite(coords).all()
        save_xyz(out/(label+'.npz'),coords,kw,atoms,n)
        if a.n_ions:
            np.savez(out/(label+'_ions.npz'),xyz=coords[:,n:].cpu().numpy(),element=atoms.element[n:],
                     res_name=atoms.res_name[n:],chain_id=atoms.chain_id[n:])
        meta[label]=safety(coords,a)
        write(out/(label+'_conf.json'),native_confidence(net,kw,z,coords))
    core.check_fp32_deterministic()
    write(out/'meta.json',meta)
    seal(out)
    print('DONE',meta['name'],meta['seed'],meta['entity'],meta['arm'],meta['eff_amp'],round(elapsed,3),
          meta['raw']['all_clash_lt20'],meta['polished']['all_clash_lt20'],
          meta['polished']['ccd_bond_outliers'],meta['polished']['all_safety_ok'],flush=True)

