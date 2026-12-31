"""Batch B native only, v0.5 FP32. Run via gpu1.sh in this directory."""
import csv,sys,os,json,time,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent
TEAM=OUT.parents[2]
B03=TEAM/'audits/b03_panel_audit'
sys.path.insert(0,str(B03))
from host05 import capture, describe, load_host, tick, tape_for, seed_all, file_sha, verify, identical, torch, np, patch, core
from confidence import native_confidence
IDS="8TNS 8EYU_A 8F0N_A 8K7W_A 8U5J_A 8U5R_A".split()
A=set("7Q48 7Q6L 7QA2 7SXP 8FYH 8Q4O".split())
SEEDS=[20261231,20261232,20261233]
def active():
    if any((TEAM/p).exists() for p in ('STOP','PAUSE')):raise SystemExit(3)
def write(p,data):
    s=json.dumps(data,indent=1,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==s
    else:
        with p.open('x') as f:f.write(s)
def capture_z(net,desc,seed):
    fn=net.diffusion_module.diffusion_conditioning
    func=fn.prepare_cache
    trunk=[]
    def save(*args,**kwargs):
        trunk.append(args[1].detach().clone())
        return func(*args,**kwargs)
    with patch.object(fn,'prepare_cache',save):
        kw,atoms,times=capture(net,desc,seed)
    z,=trunk
    assert z.dtype==torch.float32 and kw['z_trunk'] is None and kw['N_sample']==1
    return kw,atoms,z,times
@torch.no_grad()
def main(run):
    active()
    st=time.monotonic()
    path=B03/'runlist_Post21.tsv'
    with path.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==12 and not A.intersection(IDS) and {r['id'] for r in rows}==A|set(IDS)
    seqs={r['id']:r['sequence'] for r in rows if r['id'] in IDS}
    assert all(hashlib.sha256(r['sequence'].encode()).hexdigest()==r['sha256'] for r in rows)
    descs={k:describe(k,seqs[k]) for k in IDS}
    write(OUT/'input.json',list(descs.values()))
    net,state,spec=load_host(OUT,1)
    records=[]
    for seed in SEEDS:
        for k in IDS:
            active()
            path_out=OUT/k/str(seed)
            if (path_out/'metrics.json').exists():
                row=json.loads((path_out/'metrics.json').read_text())
                assert row['id']==k and row['seed']==seed and all(file_sha(path_out/n)==h for n,h in row['hashes'].items())
                records.append(row)
                continue
            path_out.mkdir(parents=True,exist_ok=True)
            kw,atoms,z,times=capture_z(net,descs[k],seed)
            tok=kw['input_feature_dict']['atom_to_token_idx'].cpu().numpy().astype('int64')
            assert set(tok)==set(range(len(seqs[k]))) and len(set(atoms.chain_id))==1
            tape=tape_for(kw,seed)
            tf=path_out/'tape.npz'
            if tf.exists():
                with np.load(tf) as t:
                    assert all(t[n].tobytes()==v.cpu().numpy().tobytes() for n,v in tape.items())
            else: np.savez(tf,**{n:v.cpu().numpy() for n,v in tape.items()})
            seed_all(seed)
            start=tick()
            pred=net.sample_diffusion(**kw)
            times['native_s']=tick()-start
            assert torch.isfinite(pred).all() and pred.dtype==torch.float32
            nf=path_out/'native.npz'
            if nf.exists():
                assert np.load(nf)['xyz'].tobytes()==pred.cpu().numpy().tobytes()
            else:
                np.savez(nf,xyz=pred.cpu().numpy(),atom_name=atoms.atom_name,token=tok,
                         res_id=atoms.res_id,res_name=atoms.res_name,chain_id=atoms.chain_id)
            baseline=pred.clone()
            t=tick()
            conf=native_confidence(net,kw,z,pred)
            times['conf_s']=tick()-t
            assert identical(baseline,pred)
            core.check_fp32_deterministic()
            write(path_out/'conf.json',conf)
            hashes={n:file_sha(path_out/n) for n in ('native.npz','tape.npz','conf.json')}
            metrics=dict(id=k,seed=seed,run=run,hashes=hashes,**times,
                         **{n:conf[n] for n in ('plddt','pde','pae','ranking_score')})
            write(path_out/'metrics.json',metrics)
            print('DONE',k,seed,times,metrics['ranking_score'],flush=True)
            records.append(metrics)
            del kw,atoms,z,tape,pred,conf,baseline
    assert len(records)==18
    spec.update(verified_after=verify(net,state),seconds=time.monotonic()-st,files=len(records),runlist_sha256=file_sha(path))
    write(OUT/f'state_{run}.json',spec)
    print('PASS',spec,flush=True)
if __name__=='__main__':
    assert sys.argv[1].isalnum()
    main(sys.argv[1])
